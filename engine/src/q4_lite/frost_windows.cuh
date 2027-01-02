// SPDX-License-Identifier: MIT
// Native methods. Only stream-local kernels may be used during independent
// capture. Event-based algorithms use a fork and join on the root graph.
    SessionState* session{};
    int max_rows=0,profile_rows=0;
    bool peer_head=false,gathered=false;
    bool replicas=option("TUNDRA_TP_VERIFY_REPLICAS");
    Local ctx[2];
    cudaEvent_t ready{},peer_window_done{};
    cudaGraph_t pending{};
    cudaGraphExec_t exec[variants][MaxT+1]{};
    Buffer<unsigned long long> times;
    int reductions=0,extra=0;
    mgpu::TransportCounts start{},layers{};
    int recorded_rows=0;

    void bind(const WeightTable& wt,SessionState& ss,int mt) override {
        if(session) {
            if(session!=&ss || mt>std::max(max_rows,32) || (mt && max_rows && max_rows!=mt)) throw std::runtime_error("TP session changed");
            if(mt) max_rows=mt;
            return;
        }
        Restore restore;
        check(cudaSetDevice(devices[0]),"init root");
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"window ready");
        if(!oracle) {
            check(cudaSetDevice(devices[1]),"window event device");
            check(cudaEventCreateWithFlags(&peer_window_done,cudaEventDisableTiming),"window completion");
            check(cudaSetDevice(devices[0]),"window root");
        }
        if(option("TUNDRA_TP_PROFILE")) times.alloc(164+8*Layers+1);
        for(int i=0;i<2;++i) ctx[i].prepare(i,devices[i],devices[0],begin,end,mixer?4096:8192,mt,ss,wt,shape);
        max_rows=mt;
        session=&ss;
        std::fprintf(stderr,"FROST SPMD controls local=1 remote=0 peer_copies=%zu rows=%d\n",ctx[1].copies.size(),mt);
    }
    void stamp(int i,cudaStream_t s) {
        if(times.ptr) timestamp<<<1,1,0,s>>>(times.ptr,i);
    }
    void report_time() {
        if(!times.ptr || !profile_rows) return;
        unsigned long long t[164]{};
        check(cudaMemcpy(t,times.ptr,sizeof(t),cudaMemcpyDeviceToHost),"TP profile");
        double ar1=0,ar2=0;
        for(int l=begin;l<end;++l) {
            if(mixer) ar1+=(t[4*l+2]-t[4*l+1])*1.e-6;
            ar2+=(t[4*l+4]-t[4*l+3])*1.e-6;
        }
        double window=(t[161]-t[0])*1.e-6;
        std::fprintf(stderr,"FROST phases T=%d local_ms=%.6f ar1_ms=%.6f ar2_ms=%.6f head_ms=%.6f\n",
                     profile_rows,window-ar1-ar2,ar1,ar2,(t[162]-t[161])*1.e-6);
    }
    void fork(cudaStream_t cs) {
        if(oracle) return;
        check(cudaEventRecord(ready,cs),"TP input ready");
        check(cudaSetDevice(devices[1]),"TP peer");
        check(cudaStreamWaitEvent(peer.stream,ready,0),"TP input wait");
        check(cudaSetDevice(devices[0]),"TP root");
    }
    void join(cudaStream_t cs) {
        if(oracle) return;
        check(cudaSetDevice(devices[1]),"TP peer");
        check(cudaEventRecord(peer.done,peer.stream),"TP peer ready");
        check(cudaSetDevice(devices[0]),"TP root");
        check(cudaStreamWaitEvent(cs,peer.done,0),"TP output wait");
    }
    bool independent(int n) const {
        if(!bus || (!mixer && replicas)) return false;
        auto algo=bus->select(n*H,mgpu::SizeClass::SmallDecode);
        return algo==mgpu::Algorithm::Posted || algo==mgpu::Algorithm::Mapped;
    }
    void reduce(int n,cudaStream_t* s) {
        ++reductions;
        float* values[]={ranks[0]->result.ptr,ranks[1]->result.ptr};
        if(bus) bus->all_reduce(values,n*H,s);
        else {
            reference_sum<<<n*H/256,256,0,s[0]>>>(values[0],values[1],values[0],option("TUNDRA_MGPU_FP32"));
            check(cudaMemcpyAsync(values[1],values[0],n*H*4,cudaMemcpyDeviceToDevice,s[0]),"virtual replica");
        }
    }
    void window(const Window& win,void* stream) override {
        Restore restore;
        const int n=win.rows;
        cudaStream_t cs=static_cast<cudaStream_t>(stream);
        cudaStream_t s[]={cs,oracle?cs:peer.stream};
        abort_capture();
        reductions=extra=0;
        if(bus) start=bus->counts();
        recorded_rows=n;
        const bool split=independent(n);
        if(split) {
            check(cudaSetDevice(devices[1]),"peer capture");
            check(cudaStreamBeginCapture(s[1],cudaStreamCaptureModeThreadLocal),"begin peer capture");
            check(cudaSetDevice(devices[0]),"root capture");
        } else fork(cs);
        try {
            stamp(0,cs);
            float* residual[]={win.residual,ctx[1].R.ptr};
            float* history[]={session->ple.hist,ctx[1].hist.ptr};
            float* snapshots[]={win.snapshots,ctx[1].snap.ptr};
            for(int i=1;i>=0;--i) {
                check(cudaSetDevice(devices[i]),"SPMD ingress");
                auto& x=ctx[i];
                if(i) copy_i32_from_mapped(x.step.ptr,win.mapped_steps,n*kStepCount,s[i]);
                if(begin) {
                    // The producer completes the packed [R, bo, inj] packet
                    // before either consumer graph launches. Retain the lazy
                    // residual until the first HC read on the receiving stage.
                    auto& rank=*ranks[i];
                    auto* packet=rank.parts.ptr;
                    check(cudaMemcpyAsync(packet,win.incoming,n*(D+H+4)*sizeof(float),
                          stage_peer?cudaMemcpyDeviceToDevice:cudaMemcpyHostToDevice,s[i]),"stage ingress");
                    copy_from_mapped(residual[i],packet,n*D,s[i]);
                    copy_from_mapped(rank.result.ptr,packet+n*D,n*H,s[i]);
                    copy_from_mapped(x.inj.ptr+MaxT*4,packet+n*(D+H),n*4,s[i]);
                } else if(i) {
                    copy_i32_from_mapped(x.token.ptr,win.mapped_tokens,n,s[i]);
                    iq_embed_rows(x.embed_type,x.embed.ptr,x.embed_row,x.token.ptr,n,H,x.mix.ptr,s[i]);
                    broadcast_streams(x.mix.ptr,residual[i],H,4,n,s[i]);
                }
                qsa_positions<<<1,128,0,s[i]>>>(i?x.step.ptr:win.steps,x.pos.ptr,shape.n_head,n);
                if(!begin && !win.self_commit) copy_from_mapped(snapshots[i]+(i?MaxT:win.max_rows)*HS,history[i],HS,s[i]);
            }
            for(int l=begin;l<end;++l) {
                bool qsa=l%4==3;
                for(int i=1;i>=0;--i) {
                    check(cudaSetDevice(devices[i]),"local mixer");
                    auto& x=ctx[i]; auto& r=*ranks[i];
                    auto st=s[i];
                    if(l==1) {
                        wait_flag_ge(win.ready,1,st);
                        copy_from_mapped(x.ple.ptr,win.mapped_ple,n*H,st);
                        x.apply_ple(n,residual[i],r.result.ptr,history[i],snapshots[i],st);
                    }
                    x.hc(l,0,n,residual[i],r,st);
#if defined(STRATA_HAVE_DFLASH2)
                    if(!i && win.tap_inputs && win.taps[l])
                        df2_tap_rows(x.mix.ptr,win.taps[l],win.tap_stride,H,1,n,st);
#endif
                    int width=x.channels/2;
                    if(qsa) {
                        x.attention(l,win,r,pools(l,i,session->qsa_states[l/4]),shape,cells,st);
                    } else x.gdn(l,n,r,st,win.self_commit);
                    native_mmvq(8,r.layer[l].mixer.ptr,r.xq.ptr,r.result.ptr,width,H,n,st);
                }
                if(mixer) {
                    stamp(4*l+1,cs);
                    reduce(n,s);
                    stamp(4*l+2,cs);
                } else if(replicas) {
                    compare_mixer(l,ranks[0]->result.ptr,n,s);
                    ++extra;
                }
                for(int i=1;i>=0;--i) {
                    check(cudaSetDevice(devices[i]),"local FFN");
                    auto& x=ctx[i]; auto& r=*ranks[i];
                    x.hc(l,1,n,residual[i],r,s[i]);
                    x.ffn(l,n,r,s[i]);
                }
                stamp(4*l+3,cs);
                reduce(n,s);
                stamp(4*l+4,cs);
#if defined(STRATA_HAVE_DFLASH2)
                if(!win.tap_inputs && win.taps[l])
                    df2_tap_gr(win.residual,D,ranks[0]->result.ptr,H,ctx[0].inj.ptr+4*MaxT,4,
                               win.taps[l],win.tap_stride,n,H,4,cs);
#endif
            }
            peer_head=end==Layers && bus && ctx[1].output.w_norm;
            gathered=false;
            check(cudaSetDevice(devices[1]),"peer final residual");
            if(end==Layers && (!peer_head || !win.fuse_head))
                gr_write_multi(residual[1],ranks[1]->result.ptr,ctx[1].inj.ptr+MaxT*4,{H,4,256},residual[1],n,s[1]);
            if(peer_head) ctx[1].hc(Layers,0,n,residual[1],*ranks[1],s[1],win.fuse_head);
            check(cudaSetDevice(devices[0]),"root final residual");
            if(end!=Layers) {
                auto* packet=ranks[0]->parts.ptr;
                copy_from_mapped(packet,win.residual,n*D,cs);
                copy_from_mapped(packet+n*D,ranks[0]->result.ptr,n*H,cs);
                copy_from_mapped(packet+n*(D+H),ctx[0].inj.ptr+MaxT*4,n*4,cs);
                check(cudaMemcpyAsync(win.outgoing,packet,n*(D+H+4)*sizeof(float),
                      stage_peer?cudaMemcpyDeviceToDevice:cudaMemcpyDeviceToHost,cs),"stage egress");
            } else if(!win.fuse_head)
                gr_write_multi(win.residual,ranks[0]->result.ptr,ctx[0].inj.ptr+MaxT*4,{H,4,256},win.residual,n,cs);
            else {
                copy_from_mapped(win.out,ranks[0]->result.ptr,n*H,cs);
                copy_from_mapped(win.inject,ctx[0].inj.ptr+MaxT*4,n*4,cs);
            }
            stamp(161,cs);
            // The last reduction only publishes the FFN result. Rank 1
            // still has to normalize it and quantize the head input. A
            // fork in the root graph does not order these two graph execs,
            // even when the same peer stream was used for both captures.
            if(split) check(cudaStreamWaitEvent(cs,peer_window_done,cudaEventWaitExternal),
                            "wait for peer head input");
            if(bus) {
                layers=bus->counts();
                reductions=int(layers.reductions-start.reductions);
                extra=int(layers.transfers-start.transfers);
            }
            if(reductions!=(end-begin)*(1+int(mixer)) || (!replicas && extra))
                throw std::runtime_error("TP collective count");
        } catch(...) {
            if(split) {
                cudaSetDevice(devices[1]);
                cudaGraph_t failed{};
                cudaStreamEndCapture(s[1],&failed);
                if(failed) cudaGraphDestroy(failed);
            }
            throw;
        }
        if(split) {
            check(cudaSetDevice(devices[1]),"peer graph");
            check(cudaStreamEndCapture(s[1],&pending),"end peer capture");
            check(cudaSetDevice(devices[0]),"root graph");
        } else join(cs);
        std::fprintf(stderr,"FROST SPMD T=%d AR=%d intra_extra=%d independent=%d ingress=0 verdict=0\n",
                     n,reductions,extra,split);
    }
    void end_head(void* cs) override {
        stamp(162,static_cast<cudaStream_t>(cs));
        if(bus) {
            auto packets=bus->counts().transfers-layers.transfers;
            std::fprintf(stderr,"FROST boundary T=%d head_packets=%zu local_input=%d full_head=%d total=%zu\n",
                         recorded_rows,packets,int(peer_head),int(gathered || !packets),reductions+extra+packets);
            peer_head=false;
            if(packets>2) throw std::runtime_error("TP head transfer count");
        }
    }
    void abort_capture() noexcept override {
        peer_head=false;
        if(pending) cudaGraphDestroy(pending);
        pending=nullptr;
    }
    void invalidate() noexcept override {
        abort_capture();
        if(oracle) return;
        int old{};
        cudaGetDevice(&old);
        cudaSetDevice(devices[1]);
        cudaStreamSynchronize(peer.stream);
        for(auto& row:exec) for(auto& g:row) {
            if(g) cudaGraphExecDestroy(g);
            g=nullptr;
        }
        cudaSetDevice(old);
    }
    void instantiate(int n,int key) override {
        if(!pending) return;
        Restore restore;
        check(cudaSetDevice(devices[1]),"instantiate rank 1");
        auto& slot=exec[key][n];
        if(slot) {
            check(cudaStreamSynchronize(peer.stream),"finish previous peer graph");
            check(cudaGraphExecDestroy(slot),"release old graph");
            slot=nullptr;
        }
        auto status=cudaGraphInstantiate(&slot,pending,nullptr,nullptr,0);
        cudaGraphDestroy(pending);
        pending=nullptr;
        check(status,"instantiate rank 1");
    }
    void launch(int n,int key,void* stream) override {
        profile_rows=n;
        if(!independent(n)) return;
        Restore restore;
        fork(static_cast<cudaStream_t>(stream));
        check(cudaSetDevice(devices[1]),"launch rank 1");
        if(!exec[key][n]) throw std::runtime_error("missing peer graph variant");
        check(cudaGraphLaunch(exec[key][n],peer.stream),"rank 1 replay");
        check(cudaEventRecord(peer_window_done,peer.stream),"publish peer head input");
    }
    void keep(const int* count,const int* mapped,void* stream) override {
        Restore restore;
        auto cs=static_cast<cudaStream_t>(stream);
        auto st=oracle?cs:peer.stream;
        fork(cs);
        ctx[0].commit(count,cs);
        check(cudaSetDevice(devices[1]),"peer commit");
        auto& x=ctx[1];
        const auto* keep=x.verdict.ptr;
        copy_i32_from_mapped(x.verdict.ptr,mapped,max_rows+2,st);
        x.commit(keep,st);
        native_qsa_indexer_append_steps_layers(x.keys.ptr,max_rows*128,keep+2,1,max_rows,0,
                                               epsilon,x.journal,x.qsas,shape,cells,rope_scaling(),st);
        if(!begin) copy_indexed(x.hist.ptr,x.snap.ptr,HS,keep+1,HS,st);
        join(cs);
    }
    void rollback(void* stream) override {
        Restore restore;
        auto cs=static_cast<cudaStream_t>(stream);
        auto st=oracle?cs:peer.stream;
        fork(cs);
        check(cudaSetDevice(devices[1]),"peer rollback");
        if(!oracle) check(cudaStreamWaitEvent(st,peer_window_done,0),"finish window before rollback");
        auto& x=ctx[1];
        if(!begin) copy_from_mapped(x.hist.ptr,x.snap.ptr+MaxT*HS,HS,st);
        copy_from_mapped(x.tail.ptr,x.tails.ptr,x.qsas*Tail,st);
        join(cs);
    }
    PromptWorkspace prompt_peer;
    int prompt_reductions=0;
    mgpu::TransportCounts prompt_start{};
    void prompt(const Prompt& root,void* stream) override {
        Restore saved;
        int l=root.layer,n=root.rows;
        if(n<=0 || n>capacity) throw std::runtime_error("TP prompt chunk exceeds the allocated tile");
        auto cs=static_cast<cudaStream_t>(stream);
        cudaStream_t s[]={cs,oracle?cs:peer.stream};
        if(l==begin) {
            if(n>=256 && option("STRATA_PF_R16")) {
                for(int i=1;i>=0;--i) if(!ctx[i].compact.ptr) {
                    check(cudaSetDevice(devices[i]),"compact residual device");
                    ctx[i].compact.alloc(capacity*D);
                }
            }
            check(cudaSetDevice(devices[0]),"prompt root stream");
            fork(cs);
            prompt_reductions=0;
            if(!root.position || next!=root.position) {
                if(root.position) restore(session->gdn_state,8192*67,cs);
                else {
                    for(int i=1;i>=0;--i) {
                        check(cudaSetDevice(devices[i]),"reset GDN");
                        auto& x=ctx[i];
                        check(cudaMemsetAsync(x.memory.ptr,0,x.gdns*x.stride()*4,s[i]),"clear recurrence");
                    }
                    if(!begin) stage(session->ple.hist,ctx[1].hist.ptr,HS*4,s);
                    for(int i=0;i<ctx[1].qsas;++i) {
                        auto& st=session->qsa_states[begin/4+i];
                        stage(st.idx_tail,ctx[1].tail.ptr+i*Tail,Tail*4,s);
                        stage(st.idx_dead,ctx[1].dead.ptr+i*128,128*4,s);
                        stage(st.idx_block_pos,ctx[1].block_pos.ptr+i,4,s);
                    }
                }
            }
            check(cudaSetDevice(devices[1]),"prompt allocation");
            prompt_peer.prepare(s[1],capacity,mixer);
            check(cudaSetDevice(devices[0]),"prompt inputs");
            stage(root.steps,prompt_peer.steps.ptr,n*kStepCount*4,s);
            if(begin) {
                // The materialized boundary is four times the AR payload.
                for(int stripe=0;stripe<4;++stripe)
                    stage(root.residual+stripe*n*H,prompt_peer.residual.ptr+stripe*n*H,n*H*4,s);
            } else {
                stage(root.block,prompt_peer.out.ptr,n*H*4,s);
                check(cudaSetDevice(devices[1]),"prompt broadcast");
                pp::gr_broadcast(prompt_peer.out.ptr,prompt_peer.residual.ptr,n,s[1]);
            }
            check(cudaSetDevice(devices[0]),"prompt root");
            if(bus) prompt_start=bus->counts();
        }
        if(l==1) stage(root.ple,prompt_peer.out.ptr,n*H*4,s);
        Prompt views[]={root,prompt_peer.view(root)};
        const int offset=164+8*l;
        float* values[]={root.block,prompt_peer.out.ptr};
        constexpr int stripe_rows=512;
        const int stripes=bus && n>stripe_rows && option("TUNDRA_TP_STRIPE")
                              ? (n+stripe_rows-1)/stripe_rows : 1;
        for(int half=0;half<2;++half) {
            const int t=offset+4*half;
            stamp(t,cs);
            for(int i=1;i>=0;--i) {
                check(cudaSetDevice(devices[i]),"local prompt");
                LocalPrompt local(views[i],ctx[i],*ranks[i],s[i]);
                if(!half && l==1) local.ple(i?ctx[1].hist.ptr:session->ple.hist);
                local.hc(half);
                if(!i) stamp(t+1,cs);
                if(half) local.ffn();
                else {
                    local.tap(true);
                    if(l%4==3) local.attention(pools(l,i,session->qsa_states[l/4]),shape,cells);
                    else local.gdn();
                }
            }
            stamp(t+2,cs);
            if(stripes>1 && (mixer || half)) {
                // Pack and exchange the next rows on the local side streams
                // while the main streams consume the preceding reduction.
                cudaStream_t copy[2];
                for(int i=1;i>=0;--i) {
                    check(cudaSetDevice(devices[i]),"start prompt copies");
                    copy[i]=ranks[i]->branch(s[i]);
                }
                for(int first=0;first<n;first+=stripe_rows) {
                    const int count=std::min(stripe_rows,n-first);
                    float* slice[]={values[0]+first*H,values[1]+first*H};
                    bus->all_reduce(slice,count*H,copy,mgpu::SizeClass::LargePrefill);
                    for(int i=1;i>=0;--i) {
                        check(cudaSetDevice(devices[i]),"consume prompt stripe");
                        ranks[i]->finish();
                        ranks[i]->join(s[i]);
                        if(!i && first+count==n) stamp(t+3,cs);
                        LocalPrompt(views[i],ctx[i],*ranks[i],s[i]).write(half,first,count);
                    }
                }
                ++prompt_reductions;
                continue;
            }
            if(mixer || half) {
                if(bus) bus->all_reduce(values,n*H,s,mgpu::SizeClass::LargePrefill);
                else {
                    reference_sum<<<n*H/256,256,0,cs>>>(values[0],values[1],values[0],option("TUNDRA_MGPU_FP32"));
                    check(cudaMemcpyAsync(values[1],values[0],n*H*4,cudaMemcpyDeviceToDevice,cs),"virtual prompt");
                }
                ++prompt_reductions;
            }
            stamp(t+3,cs);
            for(int i=1;i>=0;--i) {
                check(cudaSetDevice(devices[i]),"prompt residual");
                LocalPrompt(views[i],ctx[i],*ranks[i],s[i]).write(half);
            }
        }
        LocalPrompt(root,ctx[0],*ranks[0],cs).tap(false);
        if(l==end-1) {
            join(cs);
            if(times.ptr) {
                stamp(offset+8,cs);
                unsigned long long samples[8*Layers+1];
                check(cudaMemcpyAsync(samples,times.ptr+164,sizeof(samples),cudaMemcpyDeviceToHost,cs),"prompt profile");
                check(cudaStreamSynchronize(cs),"read prompt profile");
                double ms[8]{},qsa=0;
                for(int j=8*begin;j<8*end;++j) {
                    double dt=(samples[j+1]-samples[j])*1.e-6;
                    if(j%32==25) qsa+=dt;
                    else ms[j%8]+=dt;
                }
                std::fprintf(stderr,"FROST prompt T=%d pos=%d hc_ms=%.4f gdn_ms=%.4f qsa_ms=%.4f "
                             "ffn_ms=%.4f ar1_ms=%.4f ar2_ms=%.4f write_ms=%.4f\n",n,root.position,
                             ms[0]+ms[4],ms[1],qsa,ms[5],ms[2],ms[6],ms[3]+ms[7]);
            }
            next=root.position+n;
            if(bus) {
                auto counts=bus->counts();
                if(counts.reductions-prompt_start.reductions!=uint64_t(prompt_reductions)*stripes)
                    throw std::runtime_error("TP prompt stripe count");
                // PLE input is released asynchronously at layer one.
                if(counts.transfers-prompt_start.transfers!=size_t(!begin))
                    throw std::runtime_error("unexpected TP prompt transfer");
            }
            if(prompt_reductions!=(end-begin)*(1+int(mixer))) throw std::runtime_error("TP prompt collective count");
            if(!root.position)
                std::fprintf(stderr,"FROST SPMD prefill rows=%d AR=%d backend=%s exchanges=%d\n",
                             n,prompt_reductions,oracle?"local":peer_enabled()?"uva":"dma",
                             bus?prompt_reductions*stripes:0);
        }
    }
    // A saved prefix is an interchange format with the global, unsharded
    // head order. No checkpoint traffic is issued by graph replay.
    void checkpoint(const SessionState& ss) override {
        if(session!=&ss || next<0) return;
        Restore saved;
        check(cudaSetDevice(devices[0]),"checkpoint device");
        check(cudaDeviceSynchronize(),"checkpoint sync");
        cudaStream_t s[]={nullptr,oracle?nullptr:peer.stream};
        int words=ctx[0].stride();
        for(int i=0;i<=int(mixer);++i) {
            for(int l=0;l<ctx[0].gdns;++l) {
                auto* src=ctx[i].memory.ptr+l*words;
                if(i) {
                    auto* tmp=ranks[0]->parts.ptr;
                    if(bus) bus->transfer(1,src,0,tmp,words*4,s);
                    else check(cudaMemcpy(tmp,src,words*4,cudaMemcpyDeviceToDevice),"virtual checkpoint");
                    src=tmp;
                }
                restore_local<true><<<(words+255)/256,256>>>(src,8192*67,ss.gdn_state+l*8192*67,ctx[i].channels,i);
            }
        }
        check(cudaStreamSynchronize(nullptr),"export prefix");
    }

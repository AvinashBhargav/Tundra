// SPDX-License-Identifier: MIT
// Rank-local prompt operators use the same Q8_0 slices as the verifier.
// Temporary storage is shared by HC, GDN, attention and FFN in stream order.
namespace pp = strata::prefill;
struct PromptWorkspace {
    Buffer<float> residual,mix,out,inject,tmp;
    uint64_t bytes{};
    Buffer<uint16_t> bf,half;
    Buffer<int> steps;
    pp::Gemm gemm;
    void prepare(cudaStream_t stream,int rows,bool sharded) {
        if(tmp.ptr) return;
        const int capacity=rows;
        bytes=prompt_scratch(rows,sharded);
        std::string error;
        if(!gemm.init(stream,H*8192,error)) throw std::runtime_error(error);
        residual.alloc(capacity*D);
        mix.alloc(capacity*H); out.alloc(capacity*H); inject.alloc(capacity*4);
        bf.alloc(capacity*H); half.alloc(capacity*H); steps.alloc(capacity*kStepCount);
        tmp.alloc(bytes/sizeof(float));
    }
    Prompt view(Prompt p) {
        p.residual=residual.ptr; p.mixed=mix.ptr; p.block=out.ptr; p.inject=inject.ptr;
        p.bf=bf.ptr; p.half=half.ptr; p.steps=steps.ptr; p.ple=out.ptr; // PLE lands after the layer zero block is consumed.
        p.scratch=tmp.ptr; p.gemm=&gemm; p.bytes=bytes;
        p.tap=p.land=nullptr;
        return p;
    }
};

__global__ void half_image(const float* x,uint16_t* out) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=__half_as_ushort(__float2half_rn(x[i]));
}
__global__ void bf_image(const float* x,uint16_t* out) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=__bfloat16_as_ushort(__float2bfloat16(x[i]));
}
__global__ void swiglu(const float* g,const float* u,uint16_t* out) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=__half_as_ushort(__float2half_rn(g[i]*u[i]/(1.f+__expf(-g[i]))));
}
struct LocalPrompt {
    const Prompt& p;
    Local& x;
    Rank& r;
    pp::Gemm& gemm;
    cudaStream_t s;
    int n,l;
    const Layer& layer;
    const Control& w;
    float* base;
    LocalPrompt(const Prompt& view,Local& ctx,Rank& rank,cudaStream_t stream)
        :p(view),x(ctx),r(rank),gemm(*static_cast<pp::Gemm*>(p.gemm)),s(stream),n(p.rows),l(p.layer),
         layer(r.layer[l]),w(x.weights[l]),base(static_cast<float*>(p.scratch)) {}
    void room(const void* end) const {
        if(static_cast<const uint8_t*>(end)>static_cast<const uint8_t*>(p.scratch)+p.bytes)
            throw std::runtime_error("TP prompt workspace too small");
    }
    void reset() {
#ifdef STRATA_RTX30_CUDA
        gemm.invalidate_x_cache();
#endif
    }
    void tap(bool before) {
#if defined(STRATA_HAVE_DFLASH2)
        if(before!=p.tap_inputs) return;
        int hc=before?1:4;
        auto* src=before?p.mixed:p.residual;
        if(p.tap) df2_tap_rows(src+p.tap_first*hc*H,p.tap,p.tap_width,H,hc,p.tap_rows,s);
        if(p.land) df2_tap_rows_strided(src+p.land_first*hc*H,p.land,p.tap_width,H,hc,p.land_rows,p.land_stride,s);
#endif
    }
    void ple(float* hist) {
        const auto& pw=x.pw;
        // Convolution history is updated in order across sub-batches.
        int chunk=std::min<int>(n,p.bytes/(4*(3*D+H+4)));
        if(!chunk) throw std::runtime_error("TP prompt PLE scratch");
        for(int t=0;t<n;t+=chunk) {
            int b=std::min(n-t,chunk);
            float *key=base,*value=key+b*D,*qn=value+b*H,*gated=qn+b*D,*gate=gated+b*D;
            bf_image<<<b*H/256,256,0,s>>>(p.ple+t*H,p.bf);
            gemm.bf16(p.bf,pw.key_bf16,key,b,D,H);
            gemm.bf16(p.bf,pw.value_bf16,value,b,H,H);
            native_ple_postops_batch(key,p.residual+t*D,value,hist,pw,qn,gated,gate,b,s);
        }
    }
    // Keep PLE and interchange in FP32. Opt-in R16 carries the residual
    // from layer one and alternates the two inject buffers across reads.
    uint16_t* compact() const { return l && n>=256 ? x.compact.ptr : nullptr; }
    void write(int half,int first=0,int count=0) {
        if(!count) count=n;
        auto* xn=reinterpret_cast<uint16_t*>(base);
        auto* rs=reinterpret_cast<float*>(xn+n*(D+256))+n*256;
        auto* block=p.block+first*H;
        auto* residual=p.residual+first*D;
        auto* inject=p.inject+first*4;
        if(auto* r16=compact()) {
            auto* alternate=r.gu.ptr+first*4;
            r16+=first*D;
            if(half && l==x.end-1) {
                pp::gr_write_r16(r16,block,alternate,4,count,s);
                pp::gr_r16_to_f32(r16,residual,count*D,s);
                return;
            }
            const auto& next=x.weights[l+half].hc[1-half];
            if(!pp::gr_write_norm_rs_r16_inject(r16,block,half?alternate:inject,4,next.w_norm,
                  next.w_inject,epsilon,rs+first*4,xn+first*D,half?inject:alternate,count,s))
                throw std::runtime_error("unsupported TP R16 geometry");
            if(half && !p.tap_inputs && (p.tap || p.land))
                pp::gr_r16_to_f32(r16,residual,count*D,s);
        } else if(half && (l==0 || l==x.end-1)) {
            pp::gr_write(residual,block,inject,4,count,s);
        } else {
            const auto& next=x.weights[l+half].hc[1-half];
            pp::gr_write_norm_rs(residual,block,inject,4,next.w_norm,epsilon,rs+first*4,xn+first*D,count,s);
        }
    }
    void hc(int half) {
        const auto& a=w.hc[half];
        auto* xn=reinterpret_cast<uint16_t*>(base);
        auto* low=xn+n*D;
        auto* lo=reinterpret_cast<float*>(low+n*256);
        auto* rs=lo+n*256;
        auto* gated=rs+n*4;
        room(rs+n*4);
        reset();
        auto* r16=compact();
        bool fresh=!half && (l<=1 || l==x.begin);
        if(fresh && r16) {
            pp::gr_f32_to_r16(p.residual,r16,n*D,s);
            pp::gr_norm_rs_r16(r16,a.w_norm,epsilon,rs,xn,n,s);
        } else if(fresh) pp::gr_norm_rs(p.residual,a.w_norm,epsilon,rs,xn,n,s);
        auto matrix=[&](const uint16_t* data,const uint8_t* q8,const float* scales) -> const uint16_t* {
            if(q8) fused_gr_dequant_q8_0(q8,x.hc_matrix.ptr,256*D/32,s);
            else if(scales) hc_q8_to_bf16(data,scales,x.hc_matrix.ptr,256*D,s);
            else return data;
            return x.hc_matrix.ptr;
        };
        gemm.set_bf16_nocache(true);
        const auto* down=matrix(a.w_down,a.q8_down,a.s_down);
        if(n<128 || !pp::gr_down_silu(xn,D,down,low,n,s)) {
            gemm.bf16(xn,down,lo,n,256,D);
            pp::gr_silu(lo,low,n,s);
        }
        const auto* up=matrix(a.w_up,a.q8_up,a.s_up);
        bool fused=n>=128 && (r16?pp::gr_upmix_r16(low,up,r16,rs,a.w_norm,p.mixed,p.bf,p.half,n,s)
                                  :pp::gr_upmix(low,up,p.residual,rs,a.w_norm,p.mixed,p.bf,p.half,n,s));
        if(!fused) {
            const int batch=int((p.bytes/sizeof(float)-(gated-base))/D);
            if(!batch) throw std::runtime_error("TP HC fallback workspace");
            for(int t=0;t<n;t+=batch) {
                int count=std::min(n-t,batch);
                room(gated+count*D);
                gemm.bf16(low+t*256,up,gated,count,D,256);
                if(r16) pp::gr_mix_r_r16(r16+t*D,rs+t*4,a.w_norm,gated,p.mixed+t*H,p.bf+t*H,count,s,p.half+t*H);
                else pp::gr_mix_r(p.residual+t*D,rs+t*4,a.w_norm,gated,p.mixed+t*H,p.bf+t*H,count,s,p.half+t*H);
            }
        }
        gemm.set_bf16_nocache(false);
        if(!r16 || fresh) gemm.bf16(xn,a.w_inject,p.inject,n,4,D);
        reset();
    }
    void project(int width,const uint16_t* y) {
        reset();
        gemm.native(y,8,layer.mixer.ptr,p.block,n,H,width);
    }
    void gdn() {
        int c=x.channels,hv=c/256,gi=l-l/4-3*(x.begin/4);
        float *qkv=base,*z=qkv+n*c,*h=z+n*c/2,*ab=h+n*c,*gate=ab+n*2*hv,*beta=gate+n*hv;
        auto* y=reinterpret_cast<uint16_t*>(beta+n*hv);
        room(y+n*c/2);
        auto* proj=layer.projection.ptr;
        gemm.native(p.half,8,proj,qkv,n,c,H);
        gemm.native(p.half,8,proj+c*(H/32*34),z,n,c/2,H);
        gemm.bf16(p.bf,w.alpha,ab,n,hv,H,2*hv);
        gemm.bf16(p.bf,w.beta,ab+hv,n,hv,H,2*hv);
        pp::gdn_local_prompt(x.memory.ptr+gi*x.stride(),qkv,z,layer.conv.ptr,layer.norm.ptr,
                             ab,w.dt,w.a,gate,beta,h,qkv,y,hv,n,r.parts.ptr,Chunk*K*H*sizeof(float),s);
        project(c/2,y);
    }
    void attention(const QsaAttnPools& pools,const QsaShapes& shape,int cells) {
        int nh=int(shape.n_head),width=nh*256,kv=width/8,qi=(l-x.begin)/4;
        float *qg=base,*q=qg+2*n*width,*k=q+n*width,*v=k+n*kv,*ik=v+n*kv,*iq=ik+n*128;
        int* pos=reinterpret_cast<int*>(iq+n*512);
        int* ids=pos+((22*n+3)&~3);
        // The tail chunk may be odd. Align vector stores independently of the
        // position and index arrays; Q storage is reusable after attention.
        auto* y=reinterpret_cast<float*>(ids+((n*x.cap+3)&~3));
        auto* y16=reinterpret_cast<uint16_t*>(q);
        room(y+width*n);
        auto* proj=layer.projection.ptr;
        gemm.native(p.half,8,proj,qg,n,2*width,H);
        gemm.native(p.half,8,proj+2*width*(H/32*34),k,n,kv,H);
        gemm.native(p.half,8,proj+(2*width+kv)*(H/32*34),v,n,kv,H);
        qsa_positions<<<(nh*n+255)/256,256,0,s>>>(p.steps,pos,nh,n);
        // The native RoPE API accepts at most 65535 head rows. One
        // 8192-token tile with eight local query heads is already larger.
        constexpr int batch=32768;
        for(int row=0;row<n*nh;row+=batch)
            native_qsa_rms_norm_rope(qg+row*512,512,w.qn,q+row*256,std::min(batch,n*nh-row),
                                     256,shape.n_rot,epsilon,rope_scaling(),pos+row,s);
        native_qsa_rms_norm_rope(k,256,w.kn,k,n*nh/8,256,shape.n_rot,epsilon,rope_scaling(),pos+n*nh,s);
        kv_append_q8_steps(const_cast<int8_t*>(pools.k_q),const_cast<int8_t*>(pools.v_q),
            const_cast<uint16_t*>(pools.k_scale),const_cast<uint16_t*>(pools.v_scale),pools.page_table,
            p.steps,kStepCount,k,v,kv,n,shape,s,nullptr);
        gemm.bf16(p.bf,w.ik,ik,n,128,H);
        gemm.bf16(p.bf,w.iq,iq,n,512,H);
        native_qsa_indexer_append_batch(ik,n,p.position,0,w.ikn,epsilon,x.index[qi],shape,cells,rope_scaling(),s);
        native_qsa_rms_norm_rope(iq,128,w.iqn,iq,n*4,128,shape.n_rot,epsilon,rope_scaling(),pos+n*(nh+nh/8),s);
        // Use the same tensor-core indexer as the single-rank prompt path.
        // The index vectors are replicated, independent of local KV width.
        static const bool old_sel=std::getenv("STRATA_SELECT_OLD")!=nullptr;
        // Attention output is dead throughout selection. Reuse that region
        // for a larger tile and the optional exact two-pass key bounds.
        auto& idx=x.index[qi];
        const size_t room_bytes=p.bytes-size_t(y-base)*sizeof(float);
        const int nbid=(p.position+n)/4;
        const bool two=!old_sel && qsa_two_pass_on() && nbid+1>=qsa_two_pass_min_blocks();
        int tile=256;
        while(tile>64 && (size_t(tile)*x.blocks*sizeof(float)+
              (two?qsa_two_pass_scratch_bytes(tile,x.blocks):0)>room_bytes)) tile/=2;
        float* scores=tile==64?x.score.ptr:y;
        auto* scratch=tile==64?y:y+size_t(tile)*x.blocks;
        const size_t bytes=room_bytes-size_t(scratch-y)*sizeof(float);
        bool prepared=two && qsa_two_pass_keys(idx.pooled,nbid,tile,x.blocks,scratch,bytes,s);
        for(int t=0;t<n;t+=tile) {
            int b=std::min(tile,n-t),active=(p.position+t+b)/4+1;
            auto* steps=p.steps+t*kStepCount;
            bool scored=prepared && active>=qsa_two_pass_min_blocks() &&
                qsa_block_scores_two_pass(idx.pooled,idx.dead,iq+t*512,steps,b,tile,x.blocks,
                                          shape,scores,scratch,bytes,s,active);
            if(!scored && (old_sel || !qsa_block_scores_tc(idx.pooled,idx.dead,iq+t*512,steps,
                                                            b,x.blocks,shape,scores,s,active)))
                qsa_block_scores(*p.selector,idx.pooled,idx.dead,iq+t*512,steps,b,x.blocks,shape,scores,s,active);
            if(!scored || !qsa_block_topk_two_pass(scores,steps,b,tile,x.blocks,x.cap,shape,
                                                    ids+t*x.cap,scratch,bytes,s))
                qsa_block_topk(*p.selector,scores,steps,b,x.blocks,x.cap,shape,ids+t*x.cap,s,active);
        }
        // The gated output cannot alias q: other CTAs may still read it.
        auto* gated=reinterpret_cast<uint16_t*>(y);
        if(qsa_prompt_attn_batch_gated(q,pools,ids,p.steps,x.cap,shape,qg,gated,width,n,s)) {
            project(width,gated);
            return;
        }
        if(!qsa_prompt_attn_batch(q,pools,ids,p.steps,x.cap,shape,y,n,s)) {
            for(int t=0;t<n;t+=MaxT) qsa_decode_attn_batch(q+t*width,pools,ids+t*x.cap,
                p.steps+t*kStepCount,x.cap,shape,x.attn.ptr,y+t*width,std::min(n-t,MaxT),s);
        }
        native_qsa_gate_apply(y,qg,y,n*nh,256,s);
        half_image<<<n*width/256,256,0,s>>>(y,y16);
        project(width,y16);
    }
    void ffn() {
        float *logits=base,*prob=logits+n*E;
        int* ids=reinterpret_cast<int*>(prob+n*K);
        float *scalar=prob+2*n*K,*gate=scalar+((n+3)&~3),*up=gate+n*F,*shared=up+n*F;
        auto* y=reinterpret_cast<uint16_t*>(shared+n*H);
        room(y+n*F);
        gemm.bf16(p.bf,w.router,logits,n,E,H);
        if(!router_top10_variant(logits,n,E,K,ids,prob,s,1))
            throw std::runtime_error("TP prompt routing failed");
        gemm.bf16(p.bf,w.scalar,scalar,n,1,H);
        gemm.native(p.half,8,layer.gate.ptr,gate,n,F,H);
        gemm.native(p.half,8,layer.up.ptr,up,n,F,H);
        swiglu<<<n*F/256,256,0,s>>>(gate,up,y);
        reset();
        gemm.native(y,8,layer.down.ptr,shared,n,H,F);
        auto* parts=reinterpret_cast<float*>(y);
        int chunk=std::min<int>(n,(p.bytes/4-(parts-base))/(H*K));
        if(chunk<1) throw std::runtime_error("TP prompt FFN scratch");
        const auto& a=layer.geom;
        pf::NativeGeom geom{a.gu_type,a.d_type,a.gu_row,a.d_row,a.up_off,a.down_off};
        for(int t=0;t<n;t+=chunk) {
            int b=std::min(chunk,n-t);
            pf::group(ids+t*K,b*K,K,E,r.group.ptr,r.slot.ptr,r.src.ptr,s);
            pf::quantize_act_native(p.mixed+t*H,b,H,r.xa.ptr,s);
            pf::experts_native(layer.batch,geom,E,b*K,r.group.ptr,r.xa.ptr,r.src.ptr,r.ha.ptr,parts,s);
            pp::moe_combine(parts,r.slot.ptr,prob+t*K,shared+t*H,scalar+t,p.block+t*H,b,s);
        }
    }
};

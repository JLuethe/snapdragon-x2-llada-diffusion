"""Generate isolated X2 translation units from the pinned upstream commit."""
from pathlib import Path
import subprocess

REV = "1d2bd6a2e6907c257742c174064e1e4f17f2bb70"


def source(name):
    return subprocess.check_output(["git", "-C", "diffuse-cpp", "show",
                                    f"{REV}:src/diffuse-{name}.cpp"], text=True)


graph = source("graph")
i = graph.index("        // QKV projections")
j = graph.index("        // Add QKV biases", i)
graph = graph[:i] + """        auto qkv = block(ctx,cur,3*il,3);
        auto Q = ggml_view_2d(ctx,qkv,n_embd,N,qkv->nb[1],0);
        auto K = ggml_view_2d(ctx,qkv,n_embd,N,qkv->nb[1],qkv->nb[2]);
        auto V = ggml_view_2d(ctx,qkv,n_embd,N,qkv->nb[1],2*qkv->nb[2]);
""" + graph[j:]
graph = graph.replace("ggml_mul_mat(ctx, layer.wo, attn_out)", "block(ctx,attn_out,3*il+1)", 1)
i = graph.index("        struct ggml_tensor * gate =")
j = graph.index("        cur = ggml_add(ctx, cur, residual);", i)
graph = graph[:i] + "        cur = block(ctx,cur,3*il+2);\n" + graph[j:]
graph = graph.replace("ggml_mul_mat(ctx, model.output, cur)", "block(ctx,cur,96)", 1)
graph = graph.replace('#include "diffuse-graph.h"', '#include "diffuse-graph.h"\n#include "graph.h"', 1)
i = graph.index("        // Permute Q, K:")
j = graph.index("        // Output projection", i)
attention = graph[i:j].replace("struct ggml_tensor * attn_out =", "attn_out =")
graph = graph[:i] + """
        ggml_tensor *attn_out;
        if (getenv("LLADA_FLASH")) {
            ggml_tensor *inputs[]={Q,K,V};
            attn_out=ggml_custom_4d(ctx,GGML_TYPE_F32,4096,N,1,1,inputs,3,
                                     dispatch,1,(void*)(uintptr_t)97);
        } else {
""" + attention + "        }\n" + graph[j:]
assert graph.count("block(ctx,") == 4
Path("build/x2-graph.cpp").write_text(graph)

model = source("model").replace("/*.no_alloc = */ false", "/*.no_alloc = */ true", 1)
assert "/*.no_alloc = */ true" in model
i = model.index("    // Parse hyperparameters")
model = model[:i] + """    static Mapping source(path.c_str());
    for (int i=0; i<gguf_get_n_tensors(gctx); ++i) {
        auto t=ggml_get_tensor(meta_ctx,gguf_get_tensor_name(gctx,i));
        auto offset=gguf_get_data_offset(gctx)+gguf_get_tensor_offset(gctx,i);
        GGML_ASSERT(t && offset<=source.size && ggml_nbytes(t)<=source.size-offset);
        t->data=source.base+offset;
    }
""" + model[i:]
Path("build/x2-model.cpp").write_text('#include "layout.h"\n' + model)

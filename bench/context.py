import types, torch


def load_context(tiny=False):
    if tiny:
        from tests.test_tiny_cpu import tiny_context
        c = tiny_context(); c.l_max = 200   # room for the 160-token warmup request
        return c
    from transformers import AutoModelForCausalLM
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0), "scored runs need a T4"
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323",
                                             dtype=torch.float16).to("cuda").eval()
    eos = m.config.eos_token_id
    return types.SimpleNamespace(target=m, device="cuda", eos_id=int(eos if isinstance(eos, int) else eos[0]), max_active=8)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323")


def env_info(ctx):
    import transformers
    dev = ctx.device
    return dict(gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__,
                transformers=transformers.__version__, target_revision=getattr(ctx.target.config, "_commit_hash", None) or "8faed761d45a263340a0528343f099c05c9a4323")

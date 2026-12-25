"""Try a trained model.

    python -m model.generate --config configs/sunny_owl_puzzles.yaml            (runs the sample prompts)
    python -m model.generate --config configs/sunny_owl_puzzles.yaml --prompt "<GRADE>3<PROBLEM>math, 5 questions"
"""
from configs.schema import cli, load_config
from data.validators import check
from model.load import Generator

if __name__ == "__main__":
    p = cli(__doc__)
    p.add_argument("--prompt")
    p.add_argument("--temperature", type=float, default=0.0)
    a = p.parse_args()
    cfg = load_config(a.config, a.set, a.source)
    gen = Generator(cfg)
    if a.prompt:
        print(gen(a.prompt, a.temperature))
    else:
        for s in cfg["sample_eval_prompts"]:
            out = gen(s["prompt"], a.temperature)
            print(f"\nPROMPT   {s['prompt']}\nOUTPUT   {out}\nRESULT   {check(cfg['niche_name'], s['prompt'], out, s.get('expected'))}")

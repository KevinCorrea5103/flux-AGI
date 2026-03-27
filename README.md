<p align="center">
  <pre>
  ███████╗██╗     ██╗   ██╗██╗  ██╗
  ██╔════╝██║     ██║   ██║╚██╗██╔╝
  █████╗  ██║     ██║   ██║ ╚███╔╝
  ██╔══╝  ██║     ██║   ██║ ██╔██╗
  ██║     ███████╗╚██████╔╝██╔╝ ██╗
  ╚═╝     ╚══════╝ ╚═════╝ ╚═╝  ╚═╝
  </pre>
</p>

<p align="center">
  <strong>AGI through Implied Purpose — a self-evolving cognitive architecture where intelligence emerges from the interaction of specialized modules, not from a single monolithic model.</strong>
</p>

<p align="center">
  <a href="#the-theory"><img src="https://img.shields.io/badge/Theory-P--implicado-7C3AED?style=for-the-badge&logo=brain&logoColor=white" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Architecture-3_Levels-00D4FF?style=for-the-badge&logo=rocket&logoColor=white" /></a>
  <a href="#neural-backbone"><img src="https://img.shields.io/badge/Neural-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" /></a>
  <a href="https://www.linkedin.com/in/kevin--correa/"><img src="https://img.shields.io/badge/Author-Kevin_Correa-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Claude-Opus_4.6-7C3AED?style=flat-square&logo=anthropic&logoColor=white" />
  <img src="https://img.shields.io/badge/tests-236_passing-brightgreen?style=flat-square" />
  <img src="https://img.shields.io/badge/files-49_modules-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/lines-14%2C300+-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/self--evolutions-49+-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" />
</p>

---

## The Theory

> *"AGI will not emerge from a single model, but from the structured interaction of multiple specialized models, guided by an emergent implied purpose."*

Flux implements the **P-implicado (Implied Purpose)** framework — a theoretical model where AGI is not an object or a specific model, but a **dynamic, emergent property** that arises from the coordinated interaction of specialized modules, their environment, and feedback loops.

The core insight: for an artificial system to achieve complex, coordinated, long-term behavior, it requires **purpose** — and that purpose can emerge from the system's own dynamics, without being explicitly programmed.

### The P-implicado Equation

```
P = Σ(wi * fi/fmax) + Σ(wij * fi*fj/fmax²) + w_ξ * ξ
```

| Term | Meaning |
|------|---------|
| **Term 1** `Σ(wi * fi/fmax)` | Weighted individual module performance — how well each part works |
| **Term 2** `Σ(wij * fi*fj/fmax²)` | Interaction synergies — how well parts work **together** (more than sum of parts) |
| **Term 3** `w_ξ * ξ` | Emergence — novelty, diversity, surprise reduction; what the system generates beyond its components |

P-implicado acts as an **attractor** that guides the system toward coherent, adaptive behavior — even without explicit goal definitions. When P drops, the system enters crisis mode (sympathetic). When P is stable, it consolidates and optimizes (parasympathetic).

> For the full theoretical framework, see [claude.md](claude.md) — *"Hacia una AGI Posible: La Inteligencia Artificial General como Emergencia del Proposito Implicado"*

---

## Architecture

Flux implements a **three-level hierarchy** plus a transversal ethical module:

```
┌─────────────────────────────────────────────────────────────┐
│          LEVEL 3: IMPLIED PURPOSE (P-implicado)             │
│                                                             │
│  P-implicado Engine    Goal Engine    Operating Modes       │
│  ┌────────────────┐   ┌───────────┐  ┌──────────────────┐  │
│  │ P = T1+T2+T3   │   │ Gap goals │  │ Parasympathetic: │  │
│  │ Module health   │   │ Synergy   │  │  Stable, optimize│  │
│  │ Interaction wij │   │ Crisis    │  │ Sympathetic:     │  │
│  │ Emergence ξ     │   │ Meta      │  │  Alert, explore  │  │
│  └────────┬───────┘   └─────┬─────┘  └────────┬─────────┘  │
│           │  modulates lr    │ drives           │ modulates  │
│           │  exploration     │ actions          │ routing    │
├───────────┼─────────────────┼──────────────────┼────────────┤
│          LEVEL 2: ORCHESTRATION                             │
│                                                             │
│  Dynamic Router     Blackboard      Shared Embeddings       │
│  ┌──────────────┐  ┌────────────┐  ┌────────────────────┐  │
│  │ RL-based     │  │ Hypotheses │  │ Cross-modal space  │  │
│  │ Attention    │  │ Results    │  │ Alignment loss     │  │
│  │ Load-aware   │  │ Queries    │  │ Module projection  │  │
│  └──────┬───────┘  └──────┬─────┘  └─────────┬──────────┘  │
│         │ routes tasks     │ shared state      │ transfers   │
├─────────┼─────────────────┼───────────────────┼─────────────┤
│          LEVEL 1: BASE MODULES                              │
│                                                             │
│  World Model    Curiosity    DNC Memory    DARTS Policy     │
│  ┌──────────┐  ┌─────────┐  ┌──────────┐  ┌────────────┐  │
│  │ VAE+RSSM │  │ RND+ICM │  │ Read/    │  │ Discovers  │  │
│  │ Predicts │  │ Drives  │  │ Write    │  │ own arch   │  │
│  │ dynamics │  │ explore │  │ Attention│  │ via grads  │  │
│  └──────────┘  └─────────┘  └──────────┘  └────────────┘  │
│                                                             │
│  Meta-Learner         Self-Evolution Engine                 │
│  ┌───────────────┐    ┌──────────────────────────────────┐  │
│  │ MAML/Reptile  │    │ Reads own .py → LLM analysis →  │  │
│  │ Few-shot      │    │ Generate code → AST validate →   │  │
│  │ adaptation    │    │ Sandbox test → Fitness check →   │  │
│  └───────────────┘    │ Git commit → Auto-rollback       │  │
│                       └──────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│  TRANSVERSAL: ETHICAL CLUSTER                               │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Neural ethical evaluator (6 dimensions)              │   │
│  │ Deontological rules + consequence estimation         │   │
│  │ Learns from feedback, gates actions before execution │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start

```bash
git clone https://github.com/YOUR_USER/Flux.git
cd Flux

# Install dependencies
pip install anthropic chromadb pydantic rich httpx beautifulsoup4 torch gymnasium numpy

# Set your Anthropic API key
export ANTHROPIC_API_KEY="your-key"

# Launch Flux
python3 main.py
```

### Train the neural backbone (no API key needed)

```bash
python3 -m flux.neural.train --env CartPole-v1 --episodes 3000
```

Output shows P-implicado metrics in real time:

```
Device: mps | Env: CartPole-v1 (obs=4, act=2)
Parameters: 1,267,400
Architecture: 3-Level (Base -> Orchestration -> P-implicado)

[Ep   100] avg= 24.0 best= 31.0 q= 3.10 P= 1.85 PARA  goals=0/12 emerge= 1.0 ops={'identity'} t=14s
[Ep   500] avg= 45.0 best= 98.0 q= 8.42 P= 2.45 PARA  goals=3/20 emerge= 5.0 ops={'identity','linear'} t=60s
```

| Metric | Meaning |
|--------|---------|
| `P=2.45` | P-implicado value — system health |
| `PARA` / `SYMP` | Parasympathetic (stable) / Sympathetic (crisis) mode |
| `goals=3/20` | 3 achieved out of 20 total self-generated goals |
| `emerge=5.0` | Emergent score (novelty + diversity + surprise reduction) |
| `ops={'identity','linear'}` | Operations discovered by DARTS architecture search |

---

## Neural Backbone

Real neural networks trained via backpropagation. No LLM calls. No prompts.

| Component | What It Does | Based On | File |
|-----------|-------------|----------|------|
| **World Model** | Predicts future states in latent space | Ha & Schmidhuber 2018, DreamerV3 | `flux/neural/world_model.py` |
| **Curiosity Engine** | Intrinsic motivation via prediction error | RND (Burda 2018) + ICM (Pathak 2017) | `flux/neural/curiosity.py` |
| **DNC Memory** | Differentiable read/write external memory | Graves et al. Nature 2016 | `flux/neural/dnc.py` |
| **DARTS** | Network discovers its own architecture | Liu et al. 2019 | `flux/neural/architect.py` |
| **Meta-Learner** | Adapts to new tasks in few gradient steps | MAML (Finn 2017) + Reptile | `flux/neural/meta_learner.py` |
| **P-implicado** | Emergent purpose metric + goal engine | Correa 2026 | `flux/neural/purpose.py` |
| **Ethical Cluster** | Neural ethical evaluation (6 dimensions) | — | `flux/neural/ethics.py` |
| **Orchestrator** | Dynamic routing + blackboard + shared embeddings | — | `flux/neural/orchestrator.py` |

---

## Self-Evolution Engine

Flux rewrites its own source code. Not a metaphor. It literally:

1. Reads its own `.py` files
2. Identifies improvements via LLM analysis + vectorized code search (ChromaDB)
3. Generates new code
4. Validates syntax (AST parsing)
5. Tests in a subprocess sandbox
6. Evaluates fitness (new code must be **better**, not just different)
7. Git commits the change
8. Auto-rollbacks if something breaks

Real evolution log from a Flux session:

```
[EVOLUCION Gen 37] Add timeout and retry logic to LLM calls
[EVOLUCION Gen 38] Add dynamic tool registry for runtime tool discovery
[EVOLUCION Gen 39] Add graceful error handling for malformed JSON plans
[EVOLUCION Gen 40] Add circuit breaker pattern to prevent cascading API failures
[EVOLUCION Gen 41] Add chain-of-thought decomposition to planner
[EVOLUCION Gen 42] Add LLM response caching to reduce token usage
```

**49 generations. 54% mutation survival rate.** Like biological evolution — most mutations fail, the good ones stick.

---

## What Makes Flux Different

| | Typical AI Agent | Flux |
|-|-----------------|------|
| **Intelligence** | Single LLM API call | 3-level hierarchy with emergent purpose |
| **Purpose** | Explicitly programmed goals | P-implicado — purpose emerges from dynamics |
| **Learning** | Saves text to vector DB | Updates neural weights via backpropagation |
| **Memory** | RAG retrieval | Differentiable Neural Computer (DNC) |
| **Motivation** | Waits for user input | Curiosity engine — explores autonomously |
| **Architecture** | Fixed by developer | DARTS — discovers its own network structure |
| **Adaptation** | Prompt engineering | MAML/Reptile — adapts weights in few gradient steps |
| **Self-improvement** | None | Rewrites its own source code, tests, git commits |
| **World model** | None | VAE + RSSM — predicts outcomes before acting |
| **Ethics** | System prompt rules | Neural ethical evaluator trained from feedback |
| **Coordination** | Single model | LLMde swarm with dynamic routing + blackboard |
| **Crisis response** | Fails or retries | Sympathetic mode — rapid adaptation under pressure |

---

## Commands

| Command | What it does |
|---------|-------------|
| `/autoevolve` | Start continuous background evolution |
| `/evolve` | Run one evolution cycle |
| `/evolution` | Show full evolution history + git log |
| `/acquire <desc>` | Acquire a new capability from scratch |
| `/genetic <file> <goal>` | Optimize a file with genetic algorithms |
| `/goals` | Let Flux set its own improvement goals |
| `/pursue` | Pursue the highest-impact autonomous goal |
| `/swarm <task>` | Attack a problem with multiple specialized agents |
| `/unleash` | Run 10 rapid evolution cycles |
| `/rollback` | Undo last self-modification |
| `/status` | Full system status |

---

## Project Structure

```
Flux/
├── main.py
├── claude.md                         # P-implicado theoretical framework (paper)
├── flux/
│   ├── core.py                       # Central orchestrator
│   ├── cli.py                        # Rich terminal interface
│   │
│   ├── neural/                       # LEVEL 1: NEURAL BACKBONE (PyTorch)
│   │   ├── purpose.py                #   P-implicado engine + goal engine + operating modes
│   │   ├── ethics.py                 #   Ethical cluster (6 dimensions, learned + rules)
│   │   ├── orchestrator.py           #   Dynamic router + blackboard + shared embeddings
│   │   ├── world_model.py            #   VAE + RSSM — learns environment dynamics
│   │   ├── curiosity.py              #   RND + ICM — intrinsic motivation
│   │   ├── architect.py              #   DARTS — self-evolving architecture
│   │   ├── dnc.py                    #   Differentiable Neural Computer
│   │   ├── meta_learner.py           #   MAML + Reptile — learns to learn
│   │   ├── core.py                   #   Integrated neural AGI (v3 + P-implicado)
│   │   └── train.py                  #   Training script (Gymnasium)
│   │
│   ├── cognition/                    # LEVEL 2: LLM-POWERED REASONING
│   │   ├── planner.py                #   Goal → executable plan
│   │   ├── executor.py               #   Plan → real tool calls
│   │   ├── meta.py                   #   Self-reflection + evolution DAG
│   │   └── reasoner.py               #   Neurosymbolic reasoning
│   │
│   ├── evolution/                    # SELF-MODIFICATION ENGINE
│   │   ├── self_modifier.py          #   Read/analyze/rewrite own source
│   │   ├── capability_acquirer.py    #   Research + install + learn new skills
│   │   ├── evolution_loop.py         #   Continuous autonomous improvement
│   │   ├── genetic.py                #   AST-level mutation + novelty archive
│   │   └── agents.py                 #   Specialized agent swarm
│   │
│   ├── memory/                       # MULTI-TIER MEMORY
│   │   ├── episodic.py               #   Past experiences (ChromaDB)
│   │   ├── semantic.py               #   Knowledge base (ChromaDB)
│   │   ├── procedural.py             #   Learned skills (JSON)
│   │   ├── working.py                #   Active reasoning context
│   │   └── consolidator.py           #   Episodic → semantic distillation
│   │
│   ├── llm/
│   │   └── client.py                 # Claude API with retry + circuit breaker
│   │
│   └── tools/                        # 19+ REAL-WORLD TOOLS
│       ├── registry.py               #   Dynamic tool registration
│       ├── web.py                    #   Search + fetch
│       ├── code.py                   #   Python/shell/background execution
│       ├── filesystem.py             #   Safe file operations
│       └── system.py                 #   macOS: apps, TTS, notifications, AppleScript
│
└── tests/                            # 236 TESTS
    ├── test_neural.py                #   28 tests (P-implicado, ethics, orchestrator, DNC, etc.)
    ├── test_cognition.py             #   56 tests
    ├── test_evolution.py             #   40 tests
    ├── test_tools.py                 #   39 tests
    ├── test_memory.py                #   31 tests
    └── test_core.py                  #   12 tests
```

**49 Python files. 14,300+ lines. 236 tests. Zero external agent frameworks.**

---

## Run Tests

```bash
python3 -m pytest tests/ -v
# 236 passed in ~3s
```

---

## Roadmap

- [ ] Stabilize DARTS + DNC + RL training for consistent learning
- [ ] MCP protocol client for external tool servers
- [ ] Web dashboard for real-time P-implicado monitoring
- [ ] Voice interaction (TTS/STT with microphone)
- [ ] Multi-LLMde swarm with real model routing (local models via Ollama)
- [ ] Communication protocol alignment training (contrastive learning)
- [ ] Scale neural backbone to complex environments (Atari, MuJoCo)
- [ ] Formal verification of ethical cluster decisions

---

## Contributing

If you're interested in AGI, emergent purpose, neural architecture search, self-modifying systems, or the P-implicado framework — **contributions are welcome.**

Open an issue. Send a PR. Fork it and go wild. This is an open experiment.

---

## Citation

If you use Flux or the P-implicado framework in your research:

```bibtex
@misc{correa2026flux,
  title={Flux: AGI through Implied Purpose},
  author={Correa, Kevin},
  year={2026},
  note={Implementation of the P-implicado framework for emergent AGI},
  url={https://github.com/YOUR_USER/Flux}
}
```

---

<p align="center">
  <strong>Built by <a href="https://www.linkedin.com/in/kevin--correa/">Kevin Correa</a></strong><br/>
  <em>"AGI is not a model — it is the emergent dynamic of implied purpose."</em>
</p>

<p align="center">
  <strong>MIT License</strong> — do whatever you want with it. Build on it. Break it. Make it better.
</p>

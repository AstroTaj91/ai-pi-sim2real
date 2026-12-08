# Third-party components

Hook Lab, the simulation environment used in this study, is an in-house workflow built on open-source components. They keep their own licences.

| Component | Role in Hook Lab | Licence | Source |
| --- | --- | --- | --- |
| MiroFish | Simulation backend: knowledge graph, persona generation, run control (used unmodified through its HTTP API) | AGPL-3.0 | https://github.com/666ghj/MiroFish |
| OASIS (Open Agent Social Interaction Simulations), CAMEL-AI | Agent social-platform engine used by MiroFish | Apache-2.0 | https://github.com/camel-ai/oasis |
| Zep | Knowledge-graph memory used by MiroFish | per its terms | https://www.getzep.com |

No code from these projects is included in this repository. `simulation/hook-lab/hooklab.py` and `simulation/aipi-pilot/` are this project's own code (MIT) and talk to the backend only over HTTP. If modified MiroFish code is ever used, it will be released under AGPL-3.0 as its licence requires.

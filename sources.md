# Sources

Literature and documentation the code relies on. The thesis has the full
bibliography. Values read through a secondary source say so.

## Assignment (zadanie)

- Bohlinger, Nico, Grzegorz Czechmanowski, Maciej Krupka, Piotr Kicki, Krzysztof Walas, Jan Peters, and Davide Tateo. "One Policy to Run Them All: an End-to-end Learning Approach to Multi-Embodiment Locomotion." Proceedings of the 8th Conference on Robot Learning (CoRL 2024), PMLR 270, pp. 3356–3378 (2025). Eds. P. Agrawal, O. Kroemer, W. Burgard. arXiv:2409.06366. Trains in CPU MuJoCo and randomises ground friction, contact stiffness and damping (no ranges in the paper text).
- Liu, Min, Deepak Pathak, and Ananye Agarwal. "LocoFormer: Generalist Locomotion via Long-Context Adaptation." Proceedings of the 9th Conference on Robot Learning (CoRL 2025), PMLR 305, pp. 532–546 (2025). arXiv:2509.23745.
- MuJoCo documentation, https://mujoco.readthedocs.io: Modeling, XML Reference and Computation chapters. The code pins MuJoCo 3.3.7, so cite the documentation of that version (https://mujoco.readthedocs.io/en/3.3.7/). Every passage in the table below was verified against the MuJoCo 3.3.7 documentation sources (git tag `3.3.7`).

## MuJoCo behaviour the code relies on

| Documentation section | What it says | Used in |
|---|---|---|
| Modeling → Contact parameters | the higher-`priority` geom's parameters are used as-is; at equal priority, friction is the element-wise maximum | `srf/contact.py` (`SURFACE_PRIORITY`) |
| Computation → Contact → condim | condim 4 adds torsional, 6 adds rolling friction; both coefficients have units of length; rolling friction "can be used to model rolling friction between tires and a road" | `srf/materials.py` (`contact_material`) |
| Computation → Contact → Friction cones | an elliptic cone bounds all friction components of a contact together | `srf/materials.py` (cone correction), `scene.py` (elliptic cones) |
| Computation → Contact | "the contact point is in the middle between the two surfaces along the normal axis" | `calibration.coast_down` |
| Computation → Soft contact model → Physical realism and soft contacts | dropping strict complementarity means "the only way to initiate slip is to generate some motion in the normal direction" | `calibration.coast_down`; the `airborne` check in `cli.py` and `tests/test_materials.py` |
| Modeling → Solver parameters | `solref` = (timeconst, dampratio) of a damped spring; timeconst is kept at ≥ 2 × timestep unless `refsafe` is disabled | `calibration.py` (bisection bounds, `RIGID_SOLREF`) |
| XML Reference → asset/hfield | a height field collides as a union of triangular prisms, at most 50 contacts per geom pair; elevation is normalised to [0, 1]; height fields do not collide with planes | `srf/features.py` (rough ground, potholes) |
| XML Reference → asset/mesh | collision detection uses the convex hull of a mesh | `srf/features.py` (why potholes are not meshes) |

## Surface parameters

- Acosta, Brian, William Yang, and Michael Posa. "Validating Robotics Simulators on Real-World Impacts." IEEE Robotics and Automation Letters 7(3), 6471–6478 (2022). doi:10.1109/LRA.2022.3174367. arXiv:2110.00541. Identifies contact parameters of Drake, MuJoCo and Bullet from real data: precedent for calibrating contact parameters instead of tabulating them.
- Carpentier, Justin, Quentin Le Lidec, and Louis Montaut. "From Compliant to Rigid Contact Simulation: a Unified and Efficient Approach." Robotics: Science and Systems XX, Delft (2024), paper 108. doi:10.15607/RSS.2024.XX.108. arXiv:2405.17020.
- Wong, Jo Yung. Theory of Ground Vehicles, 3rd ed. John Wiley & Sons (2001). ISBN 0-471-35461-9. Checked in the book on 14 Oct 2026: tyre-road friction, Table 1.2, p. 29 (all 8 rigid materials match); rolling resistance, Table 1.1, p. 18, reproduced from Bosch (car tyres on concrete or asphalt 0.013, rolled gravel 0.02, unpaved road 0.05); Bekker soil parameters, Table 2.3, p. 136 (all 8 soils match). The dry-pavement C_rr of 0.015 is the 2nd edition's (1993, p. 17), read via the quotation at https://hpwizard.com/tire-friction-coefficient.html (accessed 2026-09-30); the 3rd edition's Table 1.1 gives 0.013. In the 3rd edition, 0.015 lies between the low-speed values of Eqs. 1.1 and 1.2, p. 17 (0.0136 for radial-ply and 0.0169 for bias-ply passenger-car tyres; checked 11 Nov 2026), which is how the thesis justifies it.
- Bekker, Mieczysław Gregory. Introduction to Terrain-Vehicle Systems. University of Michigan Press (1969).
- Bosch. Automotive Handbook, 4th ed. (1996). Rolling resistance, as reproduced in Wong (2001), Table 1.1. The page in the handbook itself (p. 330) was read via the hpwizard.com quotation and is unchecked.
- Schepelmann, Alexander, Colin M. Creager, Margaret P. Proctor, Kyle A. Johnson, John R. Breckenridge, Asher Elmland, Paria Naghipour Ghezeljeh, and Heather A. Oravec. "An Overview of Tire-Ground Contact Modeling Approaches for Surface Mobility Applications." NASA/TM-20250006958, NASA Glenn Research Center (July 2025). https://ntrs.nasa.gov/citations/20250006958. Table 1 (p. 8) reproduces Wong's Bekker parameters used in `srf/terramechanics.py`.
- Meirion-Griffith, Gareth, and Matthew Spenko. "A pressure-sinkage model for small-diameter wheels on compactive, deformable terrain." Journal of Terramechanics 50(1), 37–44 (2013). Summarises the authors' earlier finding that classical pressure-sinkage models lose accuracy for wheels under ~50 cm in diameter; the RC car's wheels are 10 cm (`srf/terramechanics.py`).
- Lex, Cornelia. Maximum Tire-Road Friction Coefficient Estimation. PhD thesis, TU Graz; Verlag der TU Graz (2015). ISBN 978-3-85125-423-5. Fig. 2.6 friction ranges. Online: https://austria-forum.org/web-books/en/tireroad00en2015isds/000053

## RL evaluation (`rl/`)

- Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347 (2017). The algorithm (`rl/train.py`).
- Haarnoja, Tuomas, Aurick Zhou, Pieter Abbeel, and Sergey Levine. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor." Proceedings of the 35th International Conference on Machine Learning, PMLR 80, 1861–1870 (2018). Tried instead of PPO (100k/150k steps, Dec 2026) and dropped: its runs were still improving when training stopped.
- Raffin, Antonin, Ashley Hill, Adam Gleave, Anssi Kanervisto, Maximilian Ernestus, and Noah Dormann. "Stable-Baselines3: Reliable Reinforcement Learning Implementations." Journal of Machine Learning Research 22(268), 1–8 (2021). https://jmlr.org/papers/v22/20-1364.html. The PPO implementation and its defaults (`rl/train.py`).
- Towers, Mark, et al. (16 authors). "Gymnasium: A Standard Interface for Reinforcement Learning Environments." arXiv:2407.17032 (2024); NeurIPS 2025 Datasets and Benchmarks Track (v4 of the preprint retitles it "A Standardized Interface"). The environment API (`rl/env.py`).
- Ng, Andrew Y., Daishi Harada, and Stuart Russell. "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping." Proceedings of the 16th International Conference on Machine Learning (ICML 1999), 278–287. Morgan Kaufmann. The progress term of the reward (`rl/env.py`).
- Hallak, Assaf, Dotan Di Castro, and Shie Mannor. "Contextual Markov Decision Processes." arXiv:1502.02259 (2015). The surface as a hidden context.
- Packer, Charles, Katelyn Gao, Jernej Kos, Philipp Krähenbühl, Vladlen Koltun, and Dawn Song. "Assessing Generalization in Deep Reinforcement Learning." arXiv:1810.12282 (2018). Interpolation and extrapolation: the E2 held-out split (`rl/experiments.py`).
- Henderson, Peter, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup, and David Meger. "Deep Reinforcement Learning That Matters." AAAI 32(1) (2018). doi:10.1609/aaai.v32i1.11694. Why several seeds.
- Agarwal, Rishabh, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, and Marc G. Bellemare. "Deep Reinforcement Learning at the Edge of the Statistical Precipice." NeurIPS 34 (2021). Bootstrap confidence intervals over runs (`rl/evaluate.py`).

## Textures (procedural, nothing downloaded)

- Perlin, Ken. "An image synthesizer." ACM SIGGRAPH Computer Graphics 19(3), 287–296 (1985). doi:10.1145/325165.325247. Value noise and fractal sums of octaves (fBm).
- Worley, Steven. "A cellular texture basis function." Proceedings of SIGGRAPH '96, 291–294 (1996). doi:10.1145/237170.237267. Cellular (F1/F2) noise for gravel and ice cracks.

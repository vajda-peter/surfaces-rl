# Zadanie
- Bohlinger, Nico et al. “One Policy to Run Them All: an End-to-end Learning Approach to Multi-Embodiment Locomotion.” Conference on Robot Learning (2024).
- Liu, Min et al. “LocoFormer: Generalist Locomotion via Long-context Adaptation.” ArXiv abs/2509.23745 (2025): n. pag.
- Mujoco documentation online:
  - https://mujoco.readthedocs.io/en/stable/modeling.html
  - https://mujoco.readthedocs.io/en/stable/XMLreference.html
# Surface parameters
- Acosta, Brian, William Yang, and Michael Posa. "Validating Robotics Simulators on Real-World Impacts." IEEE Robotics and Automation Letters 7(3), 6471–6478 (2022). doi:10.1109/LRA.2022.3174367. arXiv:2110.00541.
- Carpentier, Justin, Quentin Le Lidec, and Louis Montaut. "From Compliant to Rigid Contact Simulation: a Unified and Efficient Approach." Robotics: Science and Systems XX, Delft (2024), paper 108. doi:10.15607/RSS.2024.XX.108. arXiv:2405.17020.
- Wong, Jo Yung. Theory of Ground Vehicles. John Wiley & Sons (2nd ed. 1993; 3rd ed. 2001). Tyre-road friction (2nd ed. p. 26), rolling resistance (p. 17), Bekker soil parameters. Friction and rolling-resistance values were read via the quotation at https://hpwizard.com/tire-friction-coefficient.html (accessed 2026-09-30); check against the book before citing page numbers.
- Bekker, Mieczysław Gregory. Introduction to Terrain-Vehicle Systems. University of Michigan Press (1969).
- Bosch. Automotive Handbook, 4th ed. (1996), p. 330. Rolling resistance. Read via the same hpwizard.com quotation as Wong.
- Schepelmann, Alexander, Colin M. Creager, Margaret P. Proctor, Kyle A. Johnson, John R. Breckenridge, Asher Elmland, Paria Naghipour Ghezeljeh, and Heather A. Oravec. "An Overview of Tire-Ground Contact Modeling Approaches for Surface Mobility Applications." NASA/TM-20250006958, NASA Glenn Research Center (July 2025). https://ntrs.nasa.gov/citations/20250006958. Table 1 (p. 8) reproduces Wong's Bekker parameters used in `srf/terramechanics.py`.
- Lex, Cornelia. Maximum Tire-Road Friction Coefficient Estimation. PhD thesis, TU Graz; Verlag der TU Graz (2015). ISBN 978-3-85125-423-5. Fig. 2.6 friction ranges. Online: https://austria-forum.org/web-books/en/tireroad00en2015isds/000053

# Textures (procedural, nothing downloaded)
- Perlin, Ken. "An image synthesizer." ACM SIGGRAPH Computer Graphics 19(3), 287–296 (1985). doi:10.1145/325165.325247. Value noise and fractal sums of octaves (fBm).
- Worley, Steven. "A cellular texture basis function." Proceedings of SIGGRAPH '96, 291–294 (1996). doi:10.1145/237170.237267. Cellular (F1/F2) noise for gravel and ice cracks.

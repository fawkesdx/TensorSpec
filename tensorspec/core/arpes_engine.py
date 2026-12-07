import numpy as np
from tensorspec.core.arpes.one_step.chinook_wrapper import ChinookWrapper
from tensorspec.core.arpes.three_step import ThreeStepWrapper
from tensorspec.core.arpes.one_step.kkr_wrapper import KKRWrapper
from tensorspec.core.arpes.one_step.qe_proj_wrapper import QEProjARPESWrapper

class ARPESEngineRouter:
    """
    MAIN ROUTER for all ARPES calculations.
    Follows Rule 8: Never lets solver parameters bleed into UI.
    Routes GUI configs to the designated physics submodules (A, B1, B2, B3).
    """
    def __init__(self):
        # Initialize the available simulation engines
        self.engine_b1 = ChinookWrapper()
        self.engine_a = ThreeStepWrapper()
        
        # B2: polarization ARPES from QE projwfc.x projections (DFT suite tab "ARPES from QE")
        self.engine_b2 = QEProjARPESWrapper()
        self.engine_b3 = KKRWrapper()  

    def run_simulation(self, model_choice, crystal_data, experiment_kwargs):
        # --- ADD THESE DEBUG LINES ---
        print("\n[LOG 3 - ENGINE ROUTER]")
        print(f"crystal_data['fermi_energy'] incoming: {crystal_data.get('fermi_energy', 'MISSING')}")
        print(f"crystal_data['e_fermi'] incoming: {crystal_data.get('e_fermi', 'MISSING')}")
        # -----------------------------
        if model_choice == 'B1':
            # The wrapper already extracts 'fermi_energy' directly from crystal_data natively.
            self.engine_b1.build_model(crystal_data)
            return self.engine_b1.run_simulation(experiment_kwargs)
            
        elif model_choice == 'A':
            # Route to the Phenomenological Three-Step Model (Moser framework)
            return self.engine_a.run_simulation(crystal_data, experiment_kwargs)
        elif model_choice == 'B2':
            # Needs the QE run: crystal_data['structure'], ['proj_path' or 'proj'], ['upf'].
            if not all(key in crystal_data for key in ("structure", "upf")) or not (
                "proj_path" in crystal_data or "proj" in crystal_data
            ):
                raise NotImplementedError(
                    "Option B2 (ARPES from QE projections) needs a QE bands + projwfc run: "
                    "crystal_data must hold 'structure', 'upf' and 'proj_path' (atomic_proj.xml). "
                    "Use the DFT suite tab 'ARPES from QE (B2)'."
                )
            return self.engine_b2.run_simulation(crystal_data, experiment_kwargs)
        elif model_choice == 'B3':
            # Route to the true Ab-Initio Multiple Scattering Model
            return self.engine_b3.run_simulation(crystal_data, experiment_kwargs)
        else:
            raise ValueError(f"Unknown model choice: {model_choice}")
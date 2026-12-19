import jax
jax.config.update("jax_enable_x64", True)


import sys
import dill
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # bayesian_bss/
sys.path.append(str(REPO_ROOT))

import numpy as np
import argparse

from src import (
    DiscreteExperimentExecutor,
    LoggingUtilities,
    GenerateConfigs,
    PosteriorUtilities
)

# Problem definition (shared by every mode)
NSOURCES = 2
NOBS = 1000
A = np.array([
    [1, 1],
    [-0.5, 0.5]
])
B = np.linalg.inv(A)

# File written by the mode selection step and read by the narrow executor
STARTING_POINTS_FILE = 'gmm_means_starting_points.pkl'
MODE_SELECTION_REPORT_FILE = 'mode_selection_report.pkl'

# Suffixes appended to the entry-point experiment name
BROAD_SUFFIX = '_initial_condition'
NARROW_SUFFIX = '_complete_experiment'


def get_experiment_names(experiment_name):
    """
        Broad and narrow experiment names derived from the entry-point name.
    """
    return experiment_name + BROAD_SUFFIX, experiment_name + NARROW_SUFFIX


def arguments():

    parser = argparse.ArgumentParser(
        description="Discrete experiment."
    )

    parser.add_argument(
        "--experiment-name",
        required=True,
        type=str,
        help="Entry-point experiment name. Broad runs in <name>_initial_condition, narrow in <name>_complete_experiment.",
    )

    parser.add_argument(
        "--mode",
        choices=["narrow", "broad", "pipeline"],
        default="narrow",
        help="Execution mode. 'broad' and 'narrow' run one step; 'pipeline' runs broad -> mode selection -> narrow.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=100,
        help="Master seed."
    )

    parser.add_argument(
        "--first-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize a new experiment (narrow/broad modes).",
    )

    parser.add_argument(
        "--create-folder-structure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create the required output folders.",
    )

    parser.add_argument(
        "--n-realizations",
        type=int,
        default=50,
        help="Number of realizations (narrow experiment).",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default='./discrete_experiment/output',
        help="Base output directory."
    )

    return parser.parse_args()


def all_realizations_finished(experiment_dir):
    """
        True if the experiment directory exists and every realization has a SUCCESS flag.
    """
    flags = list(experiment_dir.glob('*/success_flag.pkl'))
    if len(flags) == 0:
        return False
    for flag_path in flags:
        with flag_path.open('rb') as f:
            if dill.load(f) != 'SUCCESS':
                return False
    return True


def run_experiment(
    mode,
    experiment_name,
    base_output_path,
    seed,
    n_realizations=None,
    first_run=True,
    create_folder_structure=True,
    starting_value_experiment=None
):
    """
        Runs one discrete experiment (broad or narrow), exactly as the original script did.
        n_realizations is only used in narrow mode (broad is forced to 1 realization
        inside GenerateConfigs.get_discrete_configs).
    """
    # Experiment directory
    experiment_dir = base_output_path / experiment_name

    # Get configurations
    if first_run:
        exec_configs = GenerateConfigs.get_discrete_configs(
            mode=mode,
            n_realizations=n_realizations,
            base_output_path=base_output_path,
            experiment_name=experiment_name,
            experiment_dir=experiment_dir,
            create_folder_structure=create_folder_structure,
            nsources=NSOURCES,
            nobs=NOBS,
            A=A,
            B=B,
            seed=seed,
            starting_value_experiment=starting_value_experiment
        )
    else:
        with (experiment_dir/'execution_config.pkl').open('rb') as f:
            exec_configs = dill.load(f)

        # Point the saved paths at the current layout (configs saved under final_experiment/ hold stale relative paths)
        exec_configs['general']['base_output_path'] = base_output_path
        exec_configs['general']['experiment_dir'] = experiment_dir

    # Initialize folder structure, if so specified
    if create_folder_structure:
        # Creates base output path and experiment dir
        base_output_path.mkdir(parents=True, exist_ok=True)
        experiment_dir.mkdir(exist_ok=True)

        # Creates initialization results folder
        (experiment_dir / 'initial_mode_seeking').mkdir(exist_ok=True)

        # Creates folders for individual realizations
        for r in range(exec_configs['general']['n_realizations']):
            # Overall folder for realization
            realization_dir = experiment_dir / str(r)
            realization_dir.mkdir(exist_ok=True)
            # Initialize success flag
            flag_path = realization_dir / "success_flag.pkl"
            if not flag_path.exists():
                with flag_path.open("wb") as f:
                    dill.dump("UNFINISHED", f)

    # Instantiate logger (one log per experiment)
    LoggingUtilities.configure_logging(
        log_dir=experiment_dir,
        log_type='discrete'
    )

    # Initialize executor and run
    ex = DiscreteExperimentExecutor(
        cfg=exec_configs,
        initialize=first_run
    )
    ex.run()


if __name__ == "__main__":

    # Get inputted arguments
    args = arguments()

    # Base output path and derived experiment names
    base_output_path = Path(args.output_dir)
    broad_name, narrow_name = get_experiment_names(args.experiment_name)
    broad_dir = base_output_path / broad_name
    narrow_dir = base_output_path / narrow_name

    if args.mode == 'pipeline':

        # 1. Broad sampling (skipped if already finished; resumes if started)
        if all_realizations_finished(broad_dir):
            print('Broad experiment already finished, skipping step 1.')
        else:
            run_experiment(
                mode='broad',
                experiment_name=broad_name,
                base_output_path=base_output_path,
                seed=args.seed,
                first_run=not (broad_dir / 'execution_config.pkl').exists(),
                create_folder_structure=args.create_folder_structure
            )

        # 2-3. Clustering, mode selection and export (skipped if already exported)
        if (broad_dir / STARTING_POINTS_FILE).exists():
            print('Starting points already exported, skipping steps 2-3.')
        else:
            PosteriorUtilities.select_and_export_modes(
                broad_experiment_dir=broad_dir,
                starting_points_file=STARTING_POINTS_FILE,
                report_file=MODE_SELECTION_REPORT_FILE
            )

        # 4. Narrow experiment (resumes if it already exists)
        run_experiment(
            mode='narrow',
            experiment_name=narrow_name,
            n_realizations=args.n_realizations,
            base_output_path=base_output_path,
            seed=args.seed,
            first_run=not (narrow_dir / 'execution_config.pkl').exists(),
            create_folder_structure=args.create_folder_structure,
            starting_value_experiment=broad_name
        )

    elif args.mode == 'broad':
        run_experiment(
            mode='broad',
            experiment_name=broad_name,
            base_output_path=base_output_path,
            seed=args.seed,
            first_run=args.first_run,
            create_folder_structure=args.create_folder_structure
        )
        PosteriorUtilities.select_and_export_modes(
            broad_experiment_dir=broad_dir,
            starting_points_file=STARTING_POINTS_FILE,
            report_file=MODE_SELECTION_REPORT_FILE
        )

    elif args.mode == 'narrow':
        run_experiment(
            mode='narrow',
            experiment_name=narrow_name,
            n_realizations=args.n_realizations,
            base_output_path=base_output_path,
            seed=args.seed,
            first_run=args.first_run,
            create_folder_structure=args.create_folder_structure,
            starting_value_experiment=broad_name
        )

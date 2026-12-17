"""Run configuration-driven real, synthetic, ambient, and closure workflows."""

import argparse


def Run(
    ambient_configs=None,
    external_config=None,
    real_retrieval_config=None,
    collation_config=None,
    internal_closure_config=None,
    synthetic_creation_config=None,
    synthetic_retrieval_config=None,
    synthetic_closure_config=None,
):
    """Run configured retrieval, closure, ambient, and external-closure steps."""
    configured_steps = any(
        (
            real_retrieval_config,
            collation_config,
            internal_closure_config,
            synthetic_creation_config,
            synthetic_retrieval_config,
            synthetic_closure_config,
        )
    )
    if ambient_configs is None:
        if configured_steps:
            ambient_configs = []
        else:
            ambient_input = input(
                "Ambient JSON configuration file(s), separated by semicolons "
                "(leave blank to skip): "
            ).strip()
            ambient_configs = [item.strip() for item in ambient_input.split(";") if item.strip()]
    elif isinstance(ambient_configs, str):
        ambient_configs = [ambient_configs]

    if external_config is None:
        external_config = "" if configured_steps else input(
            "External-closure JSON configuration file (leave blank to skip): "
        ).strip()

    if not any(
        (
            ambient_configs,
            external_config,
            real_retrieval_config,
            collation_config,
            internal_closure_config,
            synthetic_creation_config,
            synthetic_retrieval_config,
            synthetic_closure_config,
        )
    ):
        raise ValueError("Select at least one workflow configuration.")

    if real_retrieval_config:
        import ISARA_Data_Retrieval

        ISARA_Data_Retrieval.RunISARA(config_path=real_retrieval_config)

    if collation_config:
        import Collate_Data_Files

        Collate_Data_Files.Run(config_path=collation_config)

    if internal_closure_config:
        import Internal_Closure_Study

        Internal_Closure_Study.Run(config_path=internal_closure_config)

    if synthetic_creation_config:
        import Synthetic_Data_Creation

        Synthetic_Data_Creation.Run(config_path=synthetic_creation_config)

    if synthetic_retrieval_config:
        import Synthetic_Data_Retrieval

        Synthetic_Data_Retrieval.Run(config_path=synthetic_retrieval_config)

    if synthetic_closure_config:
        import Synthetic_Data_Closure_Study

        Synthetic_Data_Closure_Study.run(config_path=synthetic_closure_config)

    if ambient_configs:
        import Gen_Amb_Data_Files

        for config_path in ambient_configs:
            Gen_Amb_Data_Files.Run(config_path=config_path)

    if external_config:
        import External_Closure_Study

        External_Closure_Study.Run(config_path=external_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ambient",
        nargs="*",
        help="Ambient JSON configuration file(s); omit to be prompted.",
    )
    parser.add_argument(
        "--external",
        help="External-closure JSON configuration file; omit to be prompted.",
    )
    parser.add_argument("--real-retrieval", help="Step 1.1 real-data retrieval configuration.")
    parser.add_argument("--collation", help="Step 1.2 retrieval-collation configuration.")
    parser.add_argument("--internal-closure", help="Step 1.3 internal-closure configuration.")
    parser.add_argument("--synthetic-creation", help="Step 2.1 synthetic-data creation configuration.")
    parser.add_argument("--synthetic-retrieval", help="Step 2.2 synthetic retrieval configuration.")
    parser.add_argument("--synthetic-closure", help="Step 2.3 synthetic-closure configuration.")
    args = parser.parse_args()
    Run(
        ambient_configs=args.ambient,
        external_config=args.external,
        real_retrieval_config=args.real_retrieval,
        collation_config=args.collation,
        internal_closure_config=args.internal_closure,
        synthetic_creation_config=args.synthetic_creation,
        synthetic_retrieval_config=args.synthetic_retrieval,
        synthetic_closure_config=args.synthetic_closure,
    )


if __name__ == "__main__":
    main()

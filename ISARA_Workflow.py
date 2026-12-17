"""Run configured ambient-product generation and external-closure workflows."""

import argparse


def Run(ambient_configs=None, external_config=None):
    """Run zero or more ambient configurations followed by external closure."""
    if ambient_configs is None:
        ambient_input = input(
            "Ambient JSON configuration file(s), separated by semicolons "
            "(leave blank to skip): "
        ).strip()
        ambient_configs = [item.strip() for item in ambient_input.split(";") if item.strip()]
    elif isinstance(ambient_configs, str):
        ambient_configs = [ambient_configs]

    if external_config is None:
        external_config = input(
            "External-closure JSON configuration file (leave blank to skip): "
        ).strip()

    if not ambient_configs and not external_config:
        raise ValueError("Select at least one ambient configuration or an external-closure configuration.")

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
    args = parser.parse_args()
    Run(ambient_configs=args.ambient, external_config=args.external)


if __name__ == "__main__":
    main()

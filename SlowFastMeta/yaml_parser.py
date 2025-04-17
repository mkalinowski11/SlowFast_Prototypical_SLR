import yaml


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = AttrDict(value)
            elif isinstance(value, list):
                self[key] = [
                    AttrDict(item) if isinstance(item, dict) else item for item in value
                ]

    def __getattr__(self, attr):
        try:
            return self[attr]
        except KeyError:
            raise AttributeError(f"'AttrDict' object has no attribute '{attr}'")

    def __setattr__(self, attr, value):
        self[attr] = value


def load_config(yaml_file):
    """Load a YAML file and convert it into an object with attribute access."""
    with open(yaml_file, "r") as f:
        config_dict = yaml.safe_load(f)
    return AttrDict(config_dict)

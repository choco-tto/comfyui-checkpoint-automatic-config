# Checkpoint Automatic Config
# Created by Maxime
import os
import yaml
import comfy.samplers
from nodes import CheckpointLoaderSimple, MAX_RESOLUTION
from pathlib import Path

# Load checkpoint configuration
class ConfigManager:
    def __init__(self, config_path=None):
        self.script_dir = os.path.dirname(__file__)
        self.config_path = config_path or os.path.join(self.script_dir, "models_config.yaml")
        self._config = None
        self._last_modified = 0

    def readConfigFile(self):
        try:
            current_modified = os.path.getmtime(self.config_path)
            if self._config is None or current_modified > self._last_modified:
                with open(self.config_path, 'r', encoding='utf-8') as file:
                    self._config = yaml.safe_load(file)
                    self._last_modified = current_modified

                    if self._config is not None:
                        return self._config
                    else:
                        raise Exception("Config file is null.")
            else:
                return self._config
        except yaml.scanner.ScannerError as e:
            raise Exception(f"YAML parsing error in {self.config_path}: {e}")
        except IOError as e:
            raise Exception(f"File I/O error: {e}")


# Validate checkpoint configuration
def validateCheckpointConfig(config):
    if not {"steps_total", "cfg", "sampler_name", "scheduler_name"} <= config.keys():
        raise Exception(
            "Automatic checkpoint configuration: missing key(s)/value(s) in the configuration file!")

    if not isinstance(config["steps_total"], int) or config["steps_total"] < 1 or config["steps_total"] > MAX_RESOLUTION:
        raise Exception(
            f"Automatic checkpoint configuration: invalid \"steps_total\" format!", f"Got \"{config['steps_total']}\".")

    if not isinstance(config["cfg"], (int, float)) or config["cfg"] < 0.0 or config["cfg"] > 100.0:
        raise Exception(
            f"Automatic checkpoint configuration: invalid \"cfg\" format! Got \"{config['cfg']}\".")

    if not config["sampler_name"] in comfy.samplers.SAMPLER_NAMES:
        raise Exception(
            f"Automatic checkpoint configuration: invalid \"sampler_name\" format! Got \"{config['sampler_name']}\".")

    if not config["scheduler_name"] in comfy.samplers.SCHEDULER_NAMES:
        raise Exception(
            f"Automatic checkpoint configuration: invalid \"scheduler_name\" format! Got \"{config['scheduler_name']}\".")


# Globals
config_manager = ConfigManager()

# Nodes
class CheckpointAutomaticConfig(CheckpointLoaderSimple):
    @classmethod
    def INPUT_TYPES(s):
        types = super().INPUT_TYPES()
        types["required"].update({
            "automatic_config": ("BOOLEAN", {"default": True}),
            "steps_total": ("INT", {
                "default": 20,
                "min": 1,
                "max": 10000,
                "step": 1,
            }),
            "cfg": ("FLOAT", {
                    "default": 8.0,
                    "min": 0.0,
                    "max": 100.0,
                    "step": 0.1,
                    }),
            "sampler_name": (comfy.samplers.SAMPLER_NAMES, {
                             "default": "euler",
                             }),
            "scheduler_name": (comfy.samplers.SCHEDULER_NAMES, {
                               "default": "normal",
                              }),
            "prompt": ("STRING", {
                "default": "",
            }),
            "negative_prompt": ("STRING", {
                "default": "",
            }),
        })
        return types

    RETURN_TYPES = CheckpointLoaderSimple.RETURN_TYPES + (
        "INT",
        "FLOAT",
        comfy.samplers.KSampler.SAMPLERS,
        comfy.samplers.KSampler.SCHEDULERS,
        "STRING",
        "STRING",
    )

    RETURN_NAMES = CheckpointLoaderSimple.RETURN_TYPES + (
        "STEPS",
        "CFG",
        "SAMPLER",
        "SCHEDULER",
        "PROMPT",
        "NEGATIVE_PROMPT",
    )

    @classmethod
    def IS_CHANGED(self, automatic_config, steps_total, cfg, sampler_name, scheduler_name, prompt, negative_prompt, **kwargs):
        self.load_checkpoint(automatic_config, steps_total, cfg, sampler_name, scheduler_name, prompt, negative_prompt, **kwargs)
        return ""

    def load_checkpoint(self, automatic_config, steps_total, cfg, sampler_name, scheduler_name, prompt, negative_prompt, **kwargs):
        config = config_manager.readConfigFile()

        if automatic_config:
            ckpt_name = Path(kwargs["ckpt_name"]).name

            if ckpt_name in config:
                # Validate first
                validateCheckpointConfig(config[ckpt_name])

                # Assign new values
                steps_total = config[ckpt_name]["steps_total"]
                cfg = config[ckpt_name]["cfg"]
                sampler_name = config[ckpt_name]["sampler_name"]
                scheduler_name = config[ckpt_name]["scheduler_name"]
                prompt = config[ckpt_name]["prompt"]
                negative_prompt = config[ckpt_name]["negative_prompt"]

                # print assigned values
                print(
                    f"======== Applying checkpoint automatic configuration: steps: {steps_total} | cfg: {cfg} | sampler: {sampler_name} | scheduler: {scheduler_name} ========")
            else:
                raise Exception(
                    "Automatic checkpoint configuration: unknown checkpoint. Create a configuration in \"models_config.yaml\" or disable \"automatic_config\" to use this checkpoint.")

        out = super().load_checkpoint(**kwargs)
        return out + (
            steps_total,
            cfg,
            sampler_name,
            scheduler_name,
            prompt,
            negative_prompt,
        )

    CATEGORY = "Checkpoint Config Loader"


class ConfigPipe:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {},
            "optional": {
                "config_pipe": ("CONFIG_PIPE", {"forceInput": True, }),
                "model": ("MODEL", {"forceInput": True, }),
                "clip": ("CLIP", {"forceInput": True, }),
                "vae": ("VAE", {"forceInput": True, }),
                "positive": ("CONDITIONING", {"forceInput": True, }),
                "negative": ("CONDITIONING", {"forceInput": True, }),
                "latent": ("LATENT", {"forceInput": True, }),
                "image": ("IMAGE", {"forceInput": True, }),
                "steps": ("INT", {"forceInput": True, }),
                "cfg": ("FLOAT", {"forceInput": True, }),
                "sampler": (comfy.samplers.SAMPLER_NAMES, {"forceInput": True, }),
                "scheduler": (comfy.samplers.SCHEDULER_NAMES, {"forceInput": True, }),
            },
        }

    RETURN_TYPES = (
        "CONFIG_PIPE",
        "MODEL",
        "CLIP",
        "VAE",
        "CONDITIONING",
        "CONDITIONING",
        "LATENT",
        "IMAGE",
        "INT",
        "FLOAT",
        comfy.samplers.KSampler.SAMPLERS,
        comfy.samplers.KSampler.SCHEDULERS,
    )

    RETURN_NAMES = (
        "CONFIG_PIPE",
        "MODEL",
        "CLIP",
        "VAE",
        "POSITIVE",
        "NEGATIVE",
        "LATENT",
        "IMAGE",
        "STEPS",
        "CFG",
        "SAMPLER",
        "SCHEDULER",
    )

    FUNCTION = "pipe"

    def pipe(self, config_pipe=None, **kwargs):
        # Optional input keys
        keys = self.INPUT_TYPES()["optional"]
        del keys["config_pipe"]

        # Process new pipe
        pipe = config_pipe if config_pipe is not None else None
        new_pipe = {}
        for key in keys:
            v = kwargs[key] if key in kwargs else None
            new_pipe[key] = v if v is not None else pipe[
                key] if pipe is not None and key in pipe else None

        # Create new return values
        tup_list = [new_pipe,]
        for key in keys:
            tup_list.append(
                new_pipe[key] if new_pipe is not None and key in new_pipe else None)

        return tuple(tup_list)

    CATEGORY = "Checkpoint Config Loader"


# Mappings
NODE_CLASS_MAPPINGS = {
    "CheckpointAutomaticConfig": CheckpointAutomaticConfig,
    "ConfigPipe": ConfigPipe,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CheckpointAutomaticConfig": "Checkpoint Automatic Config",
    "ConfigPipe": "Config Pipe",
}

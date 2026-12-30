from pathlib import Path
import torch

from guided_transfer_learning import GuidanceMatrix

SCOUT_FILE_PREFIX = "gtl_scout"
DEFAULT_RAW_GUIDANCE_PATH = "raw_guidance_matrix.pt"
DEFAULT_MODEL_DIR = "."


class Scouts:
    def __init__(
        self,
        base_model,
        path=DEFAULT_MODEL_DIR,
        should_save_guidance=True,
        should_save_scouts=False,
        use_squared_differences=True,
    ):
        self.path = Path(path) if path else Path.cwd()
        self.should_save_guidance = should_save_guidance
        self.should_save_scouts = should_save_scouts
        self.use_squared_differences = use_squared_differences
        self.__scout_count = 0
        self.__base_model_params = self.__move_to_cpu(base_model)
        self.__sum = self.__initialize_sum()

    def __len__(self):
        return self.__scout_count

    def add_scout(self, scout_model):
        if self.should_save_scouts:
            self.__save_model(scout_model)
        scout_model = self.__move_to_cpu(scout_model)

        for layer in self.__sum:
            # v2: compute in float32, so differences from bfloat16/float16 models are not rounded again
            difference = torch.sub(
                scout_model[layer].float(), self.__base_model_params[layer].float()
            )
            self.__sum[layer] += self.__calculate_update_value(difference)
        self.__scout_count += 1

    def create_raw_guidance(
        self, device=None, path=DEFAULT_MODEL_DIR
    ) -> GuidanceMatrix:
        # v2: compute the mean on a new dict. v1 divided the running sum in place, so calling this twice divided
        # twice, and adding scouts afterwards mixed sums and means.
        if self.__scout_count == 0:
            raise ValueError("No scouts were added: call add_scout() first")
        guidance = {layer: self.__sum[layer].float() / self.__scout_count for layer in self.__sum}
        if self.should_save_guidance:
            path = Path(path) if path else self.path
            torch.save(guidance, path / DEFAULT_RAW_GUIDANCE_PATH)
        return {k: guidance[k].to(device) for k in guidance} if device else guidance

    def __calculate_update_value(self, difference):
        if self.use_squared_differences:
            return torch.square(difference)
        else:
            return torch.abs(difference)

    def __save_model(self, model):
        path = self.path / f"{SCOUT_FILE_PREFIX}_{self.__scout_count - 1}.pt"
        torch.save(model.state_dict(), path)

    @staticmethod
    def __move_to_cpu(model):
        # v2: always copy. v1 used v.cpu(), which returns the SAME tensor when the model is already on the CPU, so
        # the stored "base" changed whenever the model was trained afterwards (and the guidance became wrong).
        return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    def __initialize_sum(self):
        # v2: accumulate in float32 (v1 used the model's dtype, e.g. bfloat16, losing precision when adding scouts)
        return {
            layer: torch.zeros_like(value, dtype=torch.float32)
            for layer, value in self.__base_model_params.items()
        }

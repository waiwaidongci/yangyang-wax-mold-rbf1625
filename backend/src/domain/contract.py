"""Input contract for 工艺摆件蜡模红外点检."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-wax-mold-rbf'
TITLE = '工艺摆件蜡模红外点检'
METHOD = '基于参照工况的高斯 RBF 映射'
TEAM = '合岫工艺摆件蜡模制样间的四人质检台'
WORKFLOW = '脱蜡前对摆件模具肩线、底托、内角和基准片做四点红外读数。只看最高温度分不清内角残余热、肩底不均与全局偏移，实物复测还需按红外相机镜头和校准板分组。'
DOWNSTREAM = '交接各参照工况相似度、未知工况记录和按镜头校准块预算生成的模具温区确认单。'
RESOURCE = 'wax-pattern-thermal-spots'
SAMPLE_FILE = 'hexiu-wax-pattern-surface-t07.json'
MIN_ROWS = 35


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    shift_name: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    mold: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    lens: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    phase: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    lip_c: float = Field(ge=10, le=85)
    base_c: float = Field(ge=10, le=85)
    pocket_c: float = Field(ge=10, le=85)
    reference_c: float = Field(ge=10, le=85)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    sigma: float = Field(1.35, ge=0.55, le=2.5)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows


RULE = {"metric": 'holdout_reference_accuracy', "operator": '>=', "threshold": 0.85,
        "success_action": 'release_wax_mold_confirm_cards', "fallback_action": 'repeat_reference_coupon_capture'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }

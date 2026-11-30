from .dc_motor import DCMotor
from .hvac import HVACZone
from .thermal_process import ThermalProcess
from .water_tank import WaterTank

REGISTRY = {"water_tank": WaterTank, "dc_motor": DCMotor, "hvac": HVACZone, "thermal_process": ThermalProcess}

__all__ = ["WaterTank", "DCMotor", "HVACZone", "ThermalProcess", "REGISTRY"]

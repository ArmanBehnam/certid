"""Hand-authored DAGs in domains NOT drawn from the five published networks.

asia, child, insurance, alarm and hepar2 have been public for decades and are
plausibly memorised. These six domains are authored here, so nothing about them
can have been seen during pretraining in this form. Results on them are reported
SEPARATELY and never pooled with the published-network results.

Each DAG is a plain causal story in its domain, with interpretable variable names.
Acyclicity is enforced by ADMG.create at load time. They are deliberately of a
similar size to child/insurance so instance construction behaves comparably.
"""

from __future__ import annotations

DOMAINS: dict[str, dict] = {}


DOMAINS["crop_yield"] = dict(
    description=(
        "An agronomic model of cereal crop yield on a single farm over one season, "
        "covering soil condition, weather, fertiliser and pesticide management, "
        "crop growth and the harvested result."
    ),
    edges=[
        ("SeedVariety", "PlantHeight"),
        ("SeedVariety", "PestResistance"),
        ("SeedVariety", "GrainYield"),
        ("SoilPH", "NitrogenAvailability"),
        ("FertiliserApplied", "NitrogenAvailability"),
        ("NitrogenAvailability", "PlantHeight"),
        ("NitrogenAvailability", "LeafArea"),
        ("Rainfall", "SoilMoisture"),
        ("IrrigationVolume", "SoilMoisture"),
        ("SoilMoisture", "PlantHeight"),
        ("SoilMoisture", "GrainYield"),
        ("PestResistance", "PestPressure"),
        ("PestPressure", "PesticideApplications"),
        ("PestPressure", "LeafDamage"),
        ("PesticideApplications", "LeafDamage"),
        ("LeafDamage", "LeafArea"),
        ("LeafArea", "GrainYield"),
        ("PlantHeight", "GrainYield"),
        ("Rainfall", "HarvestMoisture"),
        ("GrainYield", "HarvestRevenue"),
        ("GrainQuality", "HarvestRevenue"),
        ("HarvestMoisture", "GrainQuality"),
    ],
)


DOMAINS["service_reliability"] = dict(
    description=(
        "A model of reliability for a web service run by a software engineering "
        "team, covering release practices, testing, production incidents, on-call "
        "response and customer impact."
    ),
    edges=[
        ("CodeChurn", "StagingFailures"),
        ("TestCoverage", "StagingFailures"),
        ("TestCoverage", "ProductionIncidents"),
        ("DeployFrequency", "CodeChurn"),
        ("DeployFrequency", "ProductionIncidents"),
        ("StagingFailures", "RollbackRate"),
        ("TrafficVolume", "CacheHitRate"),
        ("TrafficVolume", "LatencyP99"),
        ("CacheHitRate", "LatencyP99"),
        ("ProductionIncidents", "ErrorRate"),
        ("ErrorRate", "LatencyP99"),
        ("ErrorRate", "AlertVolume"),
        ("AlertVolume", "MeanTimeToDetect"),
        ("AlertNoiseRatio", "MeanTimeToDetect"),
        ("AlertVolume", "AlertNoiseRatio"),
        ("MeanTimeToDetect", "MeanTimeToRestore"),
        ("OnCallStaffing", "MeanTimeToRestore"),
        ("ProductionIncidents", "OnCallLoad"),
        ("OnCallLoad", "OnCallStaffing"),
        ("MeanTimeToRestore", "CustomerComplaints"),
        ("LatencyP99", "CustomerComplaints"),
        ("CustomerComplaints", "ChurnRate"),
    ],
)


DOMAINS["ecommerce_conversion"] = dict(
    description=(
        "A model of an online retail store's conversion funnel, covering marketing "
        "spend, site performance, pricing and promotion, product quality signals, "
        "fulfilment and repeat purchasing."
    ),
    edges=[
        ("AdSpend", "SiteTraffic"),
        ("SeasonalDemand", "SiteTraffic"),
        ("SeasonalDemand", "StockAvailability"),
        ("SiteTraffic", "ServerLoad"),
        ("ServerLoad", "PageLoadTime"),
        ("PageLoadTime", "BounceRate"),
        ("BounceRate", "ProductViews"),
        ("SiteTraffic", "ProductViews"),
        ("ListPrice", "DiscountDepth"),
        ("DiscountDepth", "EffectivePrice"),
        ("ListPrice", "EffectivePrice"),
        ("EffectivePrice", "CartAdditions"),
        ("ProductViews", "CartAdditions"),
        ("ReviewScore", "CartAdditions"),
        ("ReviewCount", "ReviewScore"),
        ("StockAvailability", "CheckoutCompletions"),
        ("CartAdditions", "CheckoutCompletions"),
        ("ShippingSpeed", "DeliveryDelay"),
        ("DeliveryDelay", "ReturnRate"),
        ("ReturnRate", "RepeatPurchaseRate"),
        ("CheckoutCompletions", "RepeatPurchaseRate"),
        ("RepeatPurchaseRate", "CustomerLifetimeValue"),
    ],
)


DOMAINS["water_treatment"] = dict(
    description=(
        "A model of a municipal drinking-water treatment plant, covering raw water "
        "quality, coagulation and filtration, disinfection, distribution network "
        "condition and consumer-reported water quality."
    ),
    edges=[
        ("RainfallUpstream", "RawTurbidity"),
        ("RainfallUpstream", "RawOrganicLoad"),
        ("RawTurbidity", "CoagulantDose"),
        ("CoagulantDose", "SettledTurbidity"),
        ("RawTurbidity", "SettledTurbidity"),
        ("FilterAge", "FilterEfficiency"),
        ("BackwashFrequency", "FilterEfficiency"),
        ("FilterEfficiency", "TreatedTurbidity"),
        ("SettledTurbidity", "TreatedTurbidity"),
        ("RawOrganicLoad", "ChlorineDemand"),
        ("TreatedTurbidity", "ChlorineDemand"),
        ("ChlorineDemand", "ChlorineDose"),
        ("ChlorineDose", "ResidualChlorine"),
        ("WaterTemperature", "ResidualChlorine"),
        ("ResidualChlorine", "BacterialCount"),
        ("PipeAge", "BiofilmPresence"),
        ("BiofilmPresence", "BacterialCount"),
        ("ChlorineDose", "TasteComplaints"),
        ("BiofilmPresence", "TasteComplaints"),
        ("BacterialCount", "BoilWaterNotice"),
    ],
)


DOMAINS["flight_delay"] = dict(
    description=(
        "A model of departure and arrival punctuality for a commercial airline, "
        "covering weather, aircraft maintenance, crew and ground operations, air "
        "traffic control and knock-on passenger effects."
    ),
    edges=[
        ("WeatherSeverity", "AirTrafficControlHold"),
        ("WeatherSeverity", "DeicingTime"),
        ("AircraftAge", "MaintenanceBacklog"),
        ("MaintenanceBacklog", "TechnicalDelay"),
        ("AircraftAge", "TechnicalDelay"),
        ("CrewDutyHours", "CrewAvailability"),
        ("CrewAvailability", "BoardingStart"),
        ("GateCongestion", "BoardingStart"),
        ("InboundArrivalDelay", "GateCongestion"),
        ("BoardingStart", "TurnaroundTime"),
        ("BaggageLoadTime", "TurnaroundTime"),
        ("PassengerLoad", "BaggageLoadTime"),
        ("PassengerLoad", "BoardingStart"),
        ("TurnaroundTime", "DepartureDelay"),
        ("TechnicalDelay", "DepartureDelay"),
        ("DeicingTime", "DepartureDelay"),
        ("AirTrafficControlHold", "DepartureDelay"),
        ("DepartureDelay", "ArrivalDelay"),
        ("EnRouteWinds", "ArrivalDelay"),
        ("ArrivalDelay", "MissedConnections"),
        ("MissedConnections", "RebookingCost"),
    ],
)


DOMAINS["building_energy"] = dict(
    description=(
        "A model of energy consumption in a commercial office building, covering "
        "weather, occupancy, building fabric, HVAC operation and metered energy "
        "use and cost."
    ),
    edges=[
        ("OutdoorTemperature", "HeatingDemand"),
        ("OutdoorTemperature", "CoolingDemand"),
        ("SolarIrradiance", "SolarGain"),
        ("WindowArea", "SolarGain"),
        ("SolarGain", "CoolingDemand"),
        ("InsulationQuality", "HeatingDemand"),
        ("BuildingAge", "InsulationQuality"),
        ("BuildingAge", "EquipmentEfficiency"),
        ("Occupancy", "InternalHeatGain"),
        ("Occupancy", "PlugLoad"),
        ("InternalHeatGain", "CoolingDemand"),
        ("ThermostatSetpoint", "HeatingDemand"),
        ("ThermostatSetpoint", "CoolingDemand"),
        ("OccupantComplaints", "ThermostatOverrides"),
        ("ThermostatOverrides", "ThermostatSetpoint"),
        ("HeatingDemand", "BoilerRuntime"),
        ("CoolingDemand", "ChillerRuntime"),
        ("EquipmentEfficiency", "ChillerRuntime"),
        ("BoilerRuntime", "GasConsumption"),
        ("ChillerRuntime", "ElectricityConsumption"),
        ("PlugLoad", "ElectricityConsumption"),
        ("ElectricityConsumption", "EnergyCost"),
        ("GasConsumption", "EnergyCost"),
    ],
)


def load_domain(name: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Returns (vertices, directed edges) and checks acyclicity via ADMG.create."""
    from graphs import ADMG

    d = DOMAINS[name]
    edges = [tuple(e) for e in d["edges"]]
    verts = sorted({w for e in edges for w in e})
    ADMG.create(verts, edges, [])          # raises on a cycle
    return verts, edges


def summary() -> dict:
    out = {}
    for name in sorted(DOMAINS):
        v, e = load_domain(name)
        out[name] = dict(n_vertices=len(v), n_edges=len(e))
    return out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    print(json.dumps(summary(), indent=2))

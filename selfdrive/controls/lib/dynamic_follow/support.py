class LeadData:
  v_lead = None
  x_lead = None
  a_lead = None
  status = False
  new_lead = False


class CarData:
  v_ego = 0.0
  a_ego = 0.0

  left_blinker = False
  right_blinker = False
  cruise_enabled = True


class dfData:
  v_egos = []
  v_rels = []


class dfProfiles:
  long = 0
  medium = 1
  short = 2
  auto = 3

  to_profile = {0: 'long', 1: 'medium', 2: 'short', 3: 'auto'}
  to_idx = {
    "LONG": long,
    "MEDIUM": medium,
    "SHORT": short,  # ← 반드시 포함
    "AUTO": auto,
    "long": long,
    "medium": medium,
    "short": short,  # ← 반드시 포함
    "auto": auto,
  }

  to_name = {
    long: "long",
    medium: "medium",
    short: "short",
    auto: "auto",
  }

  default = auto


class accelControl:
  eco = 0
  normal = 1
  sport = 2
  traffic = 3
  auto = 5

  to_profile = {0: 'eco', 1: 'normal', 2: 'sport', 3: "traffic", 4: "auto"}
  to_idx = {
    "ECO": eco,
    "NORMAL": normal,
    "SPORT": sport,
    "TRAFFIC": traffic,
    "AUTO": auto,
  }

  to_name = {
    eco: "eco",
    normal: "normal",
    sport: "sport",
    traffic: "traffic",
    auto: "auto",
  }

  default = eco

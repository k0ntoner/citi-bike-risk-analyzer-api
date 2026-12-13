"""Project settings. Every value can be overridden with an environment variable."""

import os

# GBFS discovery feed (real-time station status) for Citi Bike NYC.
GBFS_URL = os.environ.get("BIKEFLOW_GBFS_URL", "https://gbfs.lyft.com/gbfs/1.1/bkn/gbfs.json")

# GBFS feeds read by the risk forecast: station names, coordinates and capacity, and
# the live number of bikes and docks. They cover all of NYC; our stations are the ones
# whose short_name has a NETWORK_STATION_PREFIXES prefix.
GBFS_STATION_INFORMATION_URL = os.environ.get(
    "BIKEFLOW_GBFS_STATION_INFORMATION_URL",
    "https://gbfs.citibikenyc.com/gbfs/2.3/en/station_information.json",
)
GBFS_STATION_STATUS_URL = os.environ.get(
    "BIKEFLOW_GBFS_STATION_STATUS_URL",
    "https://gbfs.citibikenyc.com/gbfs/2.3/en/station_status.json",
)

# Bucket with monthly trip history files.
TRIPDATA_URL = os.environ.get("BIKEFLOW_TRIPDATA_URL", "https://s3.amazonaws.com/tripdata")

# Monthly trip file name, e.g. JC-202609-citibike-tripdata.csv.zip; only the month changes.
# Some months are published without ".csv" (JC-202510-citibike-tripdata.zip).
TRIPDATA_FILE_REGEX = os.environ.get(
    "BIKEFLOW_TRIPDATA_FILE_REGEX", r"^JC-(?P<month>\d{6})-citibike-tripdata(\.csv)?\.zip$"
)

# Monthly trip file of New York City, e.g. 202609-citibike-tripdata.zip (~1 GB). Trips from
# New York into our network are published only there; INGEST keeps just those trips.
# An empty value turns it off. Older years are yearly files (2023-...) and do not match.
INFLOW_FILE_REGEX = os.environ.get(
    "BIKEFLOW_INFLOW_FILE_REGEX", r"^(?P<month>\d{6})-citibike-tripdata(\.csv)?\.zip$"
) or None

# Station id prefixes of our network: Jersey City and Hoboken (comma-separated).
NETWORK_STATION_PREFIXES = tuple(
    p.strip() for p in os.environ.get("BIKEFLOW_NETWORK_STATION_PREFIXES", "JC,HB").split(",") if p.strip()
)

# Rolling window: how many latest published months of trips we use.
# It moves forward by itself when a new monthly file appears.
TRIPDATA_WINDOW_MONTHS = int(os.environ.get("BIKEFLOW_TRIPDATA_WINDOW_MONTHS", "12"))

# PROCESS drops this many hours at the end of the window: a trip that starts
# there may end in the next, not yet published month, so its departure is unknown.
PROCESS_DEPARTURE_BUFFER_HOURS = int(os.environ.get("BIKEFLOW_PROCESS_DEPARTURE_BUFFER_HOURS", "48"))

# TRAIN validates the models on this many latest weeks of the dataset; the
# earlier hours are the training period. The returned models are then refitted on all hours.
TRAIN_VALIDATION_WEEKS = int(os.environ.get("BIKEFLOW_TRAIN_VALIDATION_WEEKS", "4"))

# How far ahead GET /risk predicts station state, in minutes, unless ?minutes= is given.
PREDICTION_HORIZON_MINUTES = int(os.environ.get("BIKEFLOW_PREDICTION_HORIZON_MINUTES", "60"))

# Weather what-if mode: GET /risk accepts temperature_c, precipitation_mm and wind_speed_ms
# instead of the weather forecast, and the map shows sliders for them. On by default;
# set BIKEFLOW_WHAT_IF_ENABLED=false to hide it.
WHAT_IF_ENABLED = os.environ.get("BIKEFLOW_WHAT_IF_ENABLED", "true").lower() == "true"

# Automatic pipeline runs: crontab expression (minute hour day month weekday) read in
# SCHEDULE_TIMEZONE. By default 03:00 on the 5th of every month, after the monthly
# trip file is expected to be published.
SCHEDULE_CRON = os.environ.get("BIKEFLOW_SCHEDULE_CRON", "0 3 5 * *")
SCHEDULE_TIMEZONE = os.environ.get("BIKEFLOW_SCHEDULE_TIMEZONE", "America/New_York")

# Start the scheduler with the app. It runs in every worker process: serve with one worker.
SCHEDULER_ENABLED = os.environ.get("BIKEFLOW_SCHEDULER_ENABLED", "true").lower() == "true"

# Folder with all local files of the pipeline (git-ignored); runs live in {DATA_ROOT}/runs/.
DATA_ROOT = os.environ.get("BIKEFLOW_DATA_ROOT", "data")

# PostgreSQL connection (SQLAlchemy URL with the psycopg 3 driver).
# The default points to a local development database.
DATABASE_URL = os.environ.get(
    "BIKEFLOW_DATABASE_URL", "postgresql+psycopg://postgres@localhost:5432/bikeflow"
)

# Apply pending SQL migrations (migrations/*.sql) when the app starts.
MIGRATE_ON_STARTUP = os.environ.get("BIKEFLOW_MIGRATE_ON_STARTUP", "true").lower() == "true"

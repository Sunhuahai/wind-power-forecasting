"""Complete the additional wind fields on the registered seven-day GFS rows."""
from windpower.fleet.gfs_wind import backfill_wind, gust_payload_prefix, gust_range

__all__ = ["backfill_wind", "gust_payload_prefix", "gust_range"]

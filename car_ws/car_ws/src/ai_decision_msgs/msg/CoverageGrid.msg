# CoverageGrid.msg
# Coverage layer grid map (similar to nav_msgs/OccupancyGrid)

std_msgs/Header header

# Map metadata
nav_msgs/MapMetaData info

# Coverage data
# -1: unknown (not seen)
# 0-100: coverage confidence (0=seen but empty, 100=fully covered)
int8[] data

# Statistics
int32 total_cells
int32 covered_cells
int32 unknown_cells
float32 coverage_percentage

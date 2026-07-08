# SemanticEnvironmentReport.msg
# Report for LLM decision making

std_msgs/Header header

# Robot state
float32 robot_x
float32 robot_y
float32 robot_z
float32 robot_yaw

# Semantic map summary
SemanticObject[] detected_objects
int32 total_objects

# Object type statistics
string[] object_types
int32[] object_counts

# Coverage status
float32 coverage_percentage
int32 covered_cells
int32 total_cells

# Exploration status
bool exploration_complete
string[] unexplored_regions

# Recent changes
string[] recently_added_objects
string[] recently_removed_objects

# Recommendations for LLM
string suggested_action

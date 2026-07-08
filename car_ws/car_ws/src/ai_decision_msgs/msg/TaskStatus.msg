# TaskStatus.msg
# Task status message for monitoring task execution progress

string task_id
string goal
int32 current_subtask_id
int32 total_subtasks
string status  # "pending", "executing", "completed", "failed", "replanning"
string current_action
float32 progress_percentage
string timestamp
int32 semantic_map_objects
float32 robot_pose_x
float32 robot_pose_y
float32 robot_pose_z
string error_message

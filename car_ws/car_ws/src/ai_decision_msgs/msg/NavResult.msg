# NavResult.msg
# Navigation result message

string status  # "completed", "error"
string timestamp
string error_code  # "NAVIGATION_FAILED", "TIMEOUT", "OBSTACLE", ""
string message
float32 final_pose_x
float32 final_pose_y
float32 final_pose_z

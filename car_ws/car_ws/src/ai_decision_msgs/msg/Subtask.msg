# Subtask.msg
# Subtask definition

int32 id
string type  # "scan", "nav_to", "task_complete"
string params_json  # JSON string of parameters
string description
string status  # "pending", "executing", "completed", "failed"
string error_message

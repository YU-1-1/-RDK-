#ifndef AI_DECISION_TASK_ORCHESTRATOR_HPP
#define AI_DECISION_TASK_ORCHESTRATOR_HPP

#include <string>
#include <vector>
#include <map>
#include <set>
#include <memory>
#include <functional>
#include <chrono>
#include <mutex>
#include <nlohmann/json.hpp>

namespace ai_decision {

enum class SubtaskStatus {
    Pending,
    Executing,
    Completed,
    Failed,
    Skipped
};

enum class TaskPlanStatus {
    Pending,
    Executing,
    Completed,
    Failed,
    Replanning,
    Paused,
    Cancelled
};

struct NavParams {
    std::string type;  // "relative", "object", "absolute"
    std::vector<double> target;  // [x, y, z] or empty if object
    std::string object_id;  // Only for type="object"
    
    static NavParams from_json(const nlohmann::json& j) {
        NavParams params;
        if (j.contains("type")) {
            params.type = j["type"].get<std::string>();
        }
        if (j.contains("target")) {
            if (j["target"].is_array()) {
                for (const auto& val : j["target"]) {
                    params.target.push_back(val.get<double>());
                }
            } else if (j["target"].is_string()) {
                params.object_id = j["target"].get<std::string>();
            }
        }
        return params;
    }
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["type"] = type;
        if (type == "object") {
            j["target"] = object_id;
        } else {
            j["target"] = target;
        }
        return j;
    }
};

struct Subtask {
    int id;
    std::string type;  // "scan", "nav_to", "task_complete", "wait"
    nlohmann::json params;
    std::string description;
    SubtaskStatus status{SubtaskStatus::Pending};
    std::string error_message;
    int retry_count{0};
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point end_time;
    int timeout_sec{60};  // Default timeout
    
    bool is_critical() const {
        return type != "scan" && type != "wait";
    }
    
    int get_timeout() const {
        if (type == "nav_to") return 60;
        if (type == "scan") return 30;
        if (type == "wait") {
            if (params.contains("seconds")) {
                return params["seconds"].get<int>() + 5;
            }
            return 15;
        }
        return 60;
    }
    
    NavParams get_nav_params() const {
        return NavParams::from_json(params);
    }
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["id"] = id;
        j["type"] = type;
        j["params"] = params;
        j["description"] = description;
        j["status"] = subtask_status_to_string(status);
        j["retry_count"] = retry_count;
        if (!error_message.empty()) {
            j["error_message"] = error_message;
        }
        return j;
    }
    
    static std::string subtask_status_to_string(SubtaskStatus s) {
        switch (s) {
            case SubtaskStatus::Pending: return "pending";
            case SubtaskStatus::Executing: return "executing";
            case SubtaskStatus::Completed: return "completed";
            case SubtaskStatus::Failed: return "failed";
            case SubtaskStatus::Skipped: return "skipped";
            default: return "unknown";
        }
    }
};

struct TaskPlan {
    std::string task_id;
    std::string goal;
    std::vector<Subtask> subtasks;
    std::string timestamp;
    
    static TaskPlan from_json(const nlohmann::json& j) {
        TaskPlan plan;
        if (j.contains("task_id")) {
            plan.task_id = j["task_id"].get<std::string>();
        }
        if (j.contains("goal")) {
            plan.goal = j["goal"].get<std::string>();
        }
        if (j.contains("subtasks") && j["subtasks"].is_array()) {
            for (const auto& st : j["subtasks"]) {
                Subtask subtask;
                if (st.contains("id")) subtask.id = st["id"].get<int>();
                if (st.contains("type")) subtask.type = st["type"].get<std::string>();
                if (st.contains("params")) subtask.params = st["params"];
                if (st.contains("description")) subtask.description = st["description"].get<std::string>();
                plan.subtasks.push_back(subtask);
            }
        }
        if (j.contains("timestamp")) {
            plan.timestamp = j["timestamp"].get<std::string>();
        }
        return plan;
    }
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["task_id"] = task_id;
        j["goal"] = goal;
        j["subtasks"] = nlohmann::json::array();
        for (const auto& st : subtasks) {
            j["subtasks"].push_back(st.to_json());
        }
        j["timestamp"] = timestamp;
        return j;
    }
};

struct TaskStatus {
    std::string task_id;
    std::string goal;
    int current_subtask_id{0};
    int total_subtasks{0};
    TaskPlanStatus status{TaskPlanStatus::Pending};
    std::string current_action;
    float progress_percentage{0.0f};
    std::string timestamp;
    int semantic_map_objects{0};
    float robot_pose_x{0.0f};
    float robot_pose_y{0.0f};
    float robot_pose_z{0.0f};
    std::string error_message;
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["task_id"] = task_id;
        j["goal"] = goal;
        j["current_subtask_id"] = current_subtask_id;
        j["total_subtasks"] = total_subtasks;
        j["status"] = task_status_to_string(status);
        j["current_action"] = current_action;
        j["progress_percentage"] = progress_percentage;
        j["timestamp"] = timestamp;
        j["semantic_map_objects"] = semantic_map_objects;
        nlohmann::json pose;
        pose["x"] = robot_pose_x;
        pose["y"] = robot_pose_y;
        pose["z"] = robot_pose_z;
        j["robot_pose"] = pose;
        if (!error_message.empty()) {
            j["error_message"] = error_message;
        }
        return j;
    }
    
    static std::string task_status_to_string(TaskPlanStatus s) {
        switch (s) {
            case TaskPlanStatus::Pending: return "pending";
            case TaskPlanStatus::Executing: return "executing";
            case TaskPlanStatus::Completed: return "completed";
            case TaskPlanStatus::Failed: return "failed";
            case TaskPlanStatus::Replanning: return "replanning";
            case TaskPlanStatus::Paused: return "paused";
            case TaskPlanStatus::Cancelled: return "cancelled";
            default: return "unknown";
        }
    }
};

struct SubtaskResult {
    bool success{false};
    std::string message;
    std::string error_code;
    nlohmann::json data;  // Additional data (e.g., scan results)
};

class TaskOrchestrator {
public:
    using SubtaskCallback = std::function<SubtaskResult(const Subtask&)>;
    using StatusCallback = std::function<void(const TaskStatus&)>;
    
    struct Config {
        int max_replan_attempts{2};
        int max_retry_per_subtask{3};
        int default_timeout_sec{60};
        bool enable_auto_replan{true};
        bool enable_skip_non_critical{false};
    };
    
    TaskOrchestrator() = default;
    explicit TaskOrchestrator(const Config& config) : config_(config) {}
    
    bool load_plan(const std::string& json_str) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        try {
            nlohmann::json j = nlohmann::json::parse(json_str);
            current_plan_ = TaskPlan::from_json(j);
            
            if (!validate_plan(current_plan_)) {
                return false;
            }
            
            current_subtask_index_ = 0;
            replan_count_ = 0;
            status_ = TaskPlanStatus::Pending;
            
            return true;
        } catch (const std::exception& e) {
            return false;
        }
    }
    
    bool load_plan(const TaskPlan& plan) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        if (!validate_plan(plan)) {
            return false;
        }
        
        current_plan_ = plan;
        current_subtask_index_ = 0;
        replan_count_ = 0;
        status_ = TaskPlanStatus::Pending;
        
        return true;
    }
    
    Subtask* next_subtask() {
        std::lock_guard<std::mutex> lock(mutex_);
        
        if (status_ == TaskPlanStatus::Completed || status_ == TaskPlanStatus::Failed) {
            return nullptr;
        }
        
        while (static_cast<size_t>(current_subtask_index_) < current_plan_.subtasks.size()) {
            Subtask& subtask = current_plan_.subtasks[current_subtask_index_];
            
            if (subtask.status == SubtaskStatus::Pending) {
                subtask.status = SubtaskStatus::Executing;
                subtask.start_time = std::chrono::steady_clock::now();
                status_ = TaskPlanStatus::Executing;
                
                if (status_callback_) {
                    status_callback_(get_current_status_unlocked());
                }
                
                return &subtask;
            }
            
            if (subtask.status == SubtaskStatus::Executing) {
                return &subtask;
            }
            
            current_subtask_index_++;
        }
        
        return nullptr;
    }
    
    void mark_completed(int subtask_id, const SubtaskResult& /*result*/) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        for (auto& subtask : current_plan_.subtasks) {
            if (subtask.id == subtask_id) {
                subtask.status = SubtaskStatus::Completed;
                subtask.end_time = std::chrono::steady_clock::now();
                subtask.error_message = "";
                
                if (status_callback_) {
                    status_callback_(get_current_status_unlocked());
                }
                
                check_plan_completion();
                return;
            }
        }
    }
    
    void mark_failed(int subtask_id, const std::string& error, const std::string& /*error_code*/ = "") {
        std::lock_guard<std::mutex> lock(mutex_);
        
        for (auto& subtask : current_plan_.subtasks) {
            if (subtask.id == subtask_id) {
                subtask.status = SubtaskStatus::Failed;
                subtask.error_message = error;
                subtask.end_time = std::chrono::steady_clock::now();
                subtask.retry_count++;
                
                if (status_callback_) {
                    auto status = get_current_status_unlocked();
                    status.error_message = error;
                    status_callback_(status);
                }
                
                if (should_trigger_replan(subtask)) {
                    status_ = TaskPlanStatus::Replanning;
                } else if (config_.enable_skip_non_critical && !subtask.is_critical()) {
                    subtask.status = SubtaskStatus::Skipped;
                    current_subtask_index_++;
                } else {
                    status_ = TaskPlanStatus::Failed;
                }
                return;
            }
        }
    }
    
    bool is_finished() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return status_ == TaskPlanStatus::Completed || 
               status_ == TaskPlanStatus::Failed ||
               status_ == TaskPlanStatus::Cancelled;
    }
    
    bool should_replan() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return status_ == TaskPlanStatus::Replanning && replan_count_ < config_.max_replan_attempts;
    }
    
    TaskStatus get_current_status() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return get_current_status_unlocked();
    }
    
    TaskPlan get_current_plan() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_plan_;
    }
    
    void set_status_callback(StatusCallback callback) {
        status_callback_ = std::move(callback);
    }
    
    void set_subtask_callback(SubtaskCallback callback) {
        subtask_callback_ = std::move(callback);
    }
    
    int get_replan_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return replan_count_;
    }
    
    void increment_replan_count() {
        std::lock_guard<std::mutex> lock(mutex_);
        replan_count_++;
    }
    
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        current_plan_ = TaskPlan{};
        current_subtask_index_ = 0;
        replan_count_ = 0;
        status_ = TaskPlanStatus::Pending;
    }
    
    std::string get_error_context() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        nlohmann::json context;
        context["task_id"] = current_plan_.task_id;
        context["goal"] = current_plan_.goal;
        context["replan_count"] = replan_count_;
        
        nlohmann::json failed_subtasks = nlohmann::json::array();
        for (const auto& subtask : current_plan_.subtasks) {
            if (subtask.status == SubtaskStatus::Failed) {
                nlohmann::json failed;
                failed["id"] = subtask.id;
                failed["type"] = subtask.type;
                failed["error_message"] = subtask.error_message;
                failed["retry_count"] = subtask.retry_count;
                failed_subtasks.push_back(failed);
            }
        }
        context["failed_subtasks"] = failed_subtasks;
        
        nlohmann::json completed_subtasks = nlohmann::json::array();
        for (const auto& subtask : current_plan_.subtasks) {
            if (subtask.status == SubtaskStatus::Completed) {
                completed_subtasks.push_back(subtask.to_json());
            }
        }
        context["completed_subtasks"] = completed_subtasks;
        
        return context.dump();
    }
    
    std::vector<Subtask> get_completed_subtasks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<Subtask> completed;
        for (const auto& subtask : current_plan_.subtasks) {
            if (subtask.status == SubtaskStatus::Completed) {
                completed.push_back(subtask);
            }
        }
        return completed;
    }
    
    void update_plan_from_replan(const TaskPlan& new_plan) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto completed = get_completed_subtasks_unlocked();
        
        current_plan_ = new_plan;
        
        for (const auto& completed_subtask : completed) {
            for (auto& subtask : current_plan_.subtasks) {
                if (subtask.id == completed_subtask.id) {
                    subtask.status = SubtaskStatus::Completed;
                    break;
                }
            }
        }
        
        current_subtask_index_ = 0;
        for (size_t i = 0; i < current_plan_.subtasks.size(); ++i) {
            if (current_plan_.subtasks[i].status != SubtaskStatus::Completed) {
                current_subtask_index_ = static_cast<int>(i);
                break;
            }
        }
        
        status_ = TaskPlanStatus::Pending;
    }

private:
    TaskPlan current_plan_;
    int current_subtask_index_{0};
    int replan_count_{0};
    TaskPlanStatus status_{TaskPlanStatus::Pending};
    Config config_;
    mutable std::mutex mutex_;
    StatusCallback status_callback_;
    SubtaskCallback subtask_callback_;
    
    bool validate_plan(const TaskPlan& plan) const {
        if (plan.subtasks.empty()) {
            return false;
        }
        
        std::set<int> ids;
        for (const auto& subtask : plan.subtasks) {
            if (ids.count(subtask.id) > 0) {
                return false;
            }
            ids.insert(subtask.id);
            
            if (!is_valid_subtask_type(subtask.type)) {
                return false;
            }
            
            if (subtask.type == "nav_to") {
                if (!subtask.params.contains("type") || !subtask.params.contains("target")) {
                    return false;
                }
                std::string nav_type = subtask.params["type"].get<std::string>();
                if (nav_type != "relative" && nav_type != "object" && nav_type != "absolute") {
                    return false;
                }
            }
        }
        
        return true;
    }
    
    bool is_valid_subtask_type(const std::string& type) const {
        static const std::set<std::string> valid_types = {
            "scan", "nav_to", "task_complete", "wait"
        };
        return valid_types.count(type) > 0;
    }
    
    bool should_trigger_replan(const Subtask& subtask) const {
        if (!config_.enable_auto_replan) {
            return false;
        }
        
        if (replan_count_ >= config_.max_replan_attempts) {
            return false;
        }
        
        if (subtask.retry_count < config_.max_retry_per_subtask) {
            return false;
        }
        
        return true;
    }
    
    void check_plan_completion() {
        bool all_completed = true;
        
        for (const auto& subtask : current_plan_.subtasks) {
            if (subtask.status == SubtaskStatus::Pending || 
                subtask.status == SubtaskStatus::Executing) {
                all_completed = false;
            }
        }
        
        if (all_completed) {
            status_ = TaskPlanStatus::Completed;
        }
    }
    
    TaskStatus get_current_status_unlocked() const {
        TaskStatus status;
        status.task_id = current_plan_.task_id;
        status.goal = current_plan_.goal;
        status.total_subtasks = static_cast<int>(current_plan_.subtasks.size());
        status.status = status_;
        
        int completed = 0;
        for (const auto& subtask : current_plan_.subtasks) {
            if (subtask.status == SubtaskStatus::Completed || 
                subtask.status == SubtaskStatus::Skipped) {
                completed++;
            }
            if (subtask.status == SubtaskStatus::Executing) {
                status.current_subtask_id = subtask.id;
                status.current_action = subtask.type;
            }
        }
        
        if (status.total_subtasks > 0) {
            status.progress_percentage = static_cast<float>(completed) / status.total_subtasks * 100.0f;
        }
        
        return status;
    }
    
    std::vector<Subtask> get_completed_subtasks_unlocked() const {
        std::vector<Subtask> completed;
        for (const auto& subtask : current_plan_.subtasks) {
            if (subtask.status == SubtaskStatus::Completed) {
                completed.push_back(subtask);
            }
        }
        return completed;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_TASK_ORCHESTRATOR_HPP

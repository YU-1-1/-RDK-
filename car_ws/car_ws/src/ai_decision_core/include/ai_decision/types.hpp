#ifndef AI_DECISION_TYPES_HPP
#define AI_DECISION_TYPES_HPP

#include <string>
#include <variant>
#include <vector>
#include <optional>
#include <nlohmann/json.hpp>

namespace ai_decision {

// LLM 输出的高层动作
enum class ActionType {
    Goto,       // 导航到某点或某物
    Search,     // 观察当前区域
    Explore,    // 探索未知区域
    Dialog,     // 与用户对话
    Grasp,      // 夹取物体
    Release,    // 放下物体
    TaskComplete,
    Unknown
};

// Goto 参数：可以导航到坐标、物体
struct GotoParams {
    enum class TargetType {
        Object,         // 导航到物体（如 "table"）
        RelativeCoord,  // 相对坐标（距离, 角度）
        AbsoluteCoord   // 绝对坐标（x, y）
    };
    
    TargetType target_type{TargetType::Object};
    std::string target_object;      // 目标物体名称
    float relative_distance{0.0f};  // 相对距离（米）
    float relative_angle{0.0f};     // 相对角度（度）
    float absolute_x{0.0f};         // 绝对坐标 x
    float absolute_y{0.0f};         // 绝对坐标 y
};

// Search 参数：观察当前区域，可选指定目标物体
struct SearchParams {
    std::string target_object;  // 可选：指定要搜索的物体
    bool scan_360{false};       // 是否 360 度扫描
};

// Explore 参数：探索未知区域
struct ExploreParams {
    std::string target_object;  // 探索时寻找的目标（可选）
    int selected_frontier_id{-1};  // LLM 选择的 frontier ID
};

// Dialog 参数：与用户对话
struct DialogParams {
    std::string content;        // 对话内容
    bool is_confirmation{false}; // 是否是确认问题
};

// TaskComplete 参数
struct TaskCompleteParams {};

// Grasp 参数：夹取物体
struct GraspParams {
    std::string target_object;  // 目标物体名称（如 "red cup", "black block"）
};

// Release 参数：放下物体
struct ReleaseParams {
    std::string target_location;  // 放下位置（可选）
};

using ActionParams = std::variant<
    GotoParams,
    SearchParams,
    ExploreParams,
    DialogParams,
    GraspParams,
    ReleaseParams,
    TaskCompleteParams
>;

// LLM 输出的动作
struct Action {
    ActionType type{ActionType::Unknown};
    ActionParams params;
    std::string thought;
    
    static std::string action_type_to_string(ActionType t) {
        switch (t) {
            case ActionType::Goto: return "goto";
            case ActionType::Search: return "search";
            case ActionType::Explore: return "explore";
            case ActionType::Dialog: return "dialog";
            case ActionType::Grasp: return "grasp";
            case ActionType::Release: return "release";
            case ActionType::TaskComplete: return "task_complete";
            default: return "unknown";
        }
    }
    
    static ActionType string_to_action_type(const std::string& s) {
        if (s == "goto" || s == "go_to") return ActionType::Goto;
        if (s == "search") return ActionType::Search;
        if (s == "explore") return ActionType::Explore;
        if (s == "dialog") return ActionType::Dialog;
        if (s == "grasp") return ActionType::Grasp;
        if (s == "release") return ActionType::Release;
        if (s == "task_complete") return ActionType::TaskComplete;
        return ActionType::Unknown;
    }
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["thought"] = thought;
        j["action"] = action_type_to_string(type);
        j["params"] = params_to_json();
        return j;
    }
    
private:
    nlohmann::json params_to_json() const {
        nlohmann::json j;
        
        if (auto* p = std::get_if<GotoParams>(&params)) {
            if (p->target_type == GotoParams::TargetType::Object) {
                j["target"] = p->target_object;
            } else if (p->target_type == GotoParams::TargetType::RelativeCoord) {
                j["distance"] = p->relative_distance;
                j["angle"] = p->relative_angle;
            } else {
                j["x"] = p->absolute_x;
                j["y"] = p->absolute_y;
            }
        } else if (auto* p = std::get_if<SearchParams>(&params)) {
            j["target"] = p->target_object;
            j["scan_360"] = p->scan_360;
        } else if (auto* p = std::get_if<ExploreParams>(&params)) {
            j["target"] = p->target_object;
        } else if (auto* p = std::get_if<DialogParams>(&params)) {
            j["content"] = p->content;
        } else if (auto* p = std::get_if<GraspParams>(&params)) {
            j["target"] = p->target_object;
        } else if (auto* p = std::get_if<ReleaseParams>(&params)) {
            if (!p->target_location.empty()) {
                j["location"] = p->target_location;
            }
        }
        
        return j;
    }
};

// 检测到的物体
struct DetectedObject {
    std::string id;
    std::string type;
    float confidence{0.0f};
    float distance{0.0f};      // 相对机器人的距离（米）
    float angle{0.0f};         // 相对机器人的角度（度）
    float world_x{0.0f};       // 世界坐标 x
    float world_y{0.0f};       // 世界坐标 y
    bool verified{false};      // 是否已验证
    bool masked{false};        // 是否被屏蔽
};

// 扫描结果
struct ScanResult {
    std::string scan_id;
    std::vector<DetectedObject> objects;
    std::string raw_description;
};

// 动作执行结果
struct ActionResult {
    bool success{false};
    std::string message;
    std::string function_return;  // 返回给 LLM 的信息
    std::optional<ScanResult> scan_result;
};

// 历史记录
struct HistoryEntry {
    Action action;
    ActionResult result;
};

// 决策上下文
struct DecisionContext {
    std::string user_goal;
    std::string current_target;
    std::vector<HistoryEntry> history;
    std::string user_feedback;
    int iteration_count{0};
    
    static constexpr int MAX_HISTORY = 20;
    
    void add_history(const Action& action, const ActionResult& result) {
        history.push_back({action, result});
        if (static_cast<int>(history.size()) > MAX_HISTORY) {
            history.erase(history.begin());
        }
    }
    
    void clear() {
        history.clear();
        user_feedback.clear();
        iteration_count = 0;
    }
};

// 循环状态
enum class LoopState {
    Running,
    WaitingForUser,
    Completed,
    Failed,
    Cancelled
};

struct LoopStatus {
    LoopState state{LoopState::Running};
    std::string current_thought;
    std::string current_action;
    std::string last_result;
    std::string dialog_message;
    int iteration{0};
    
    static std::string loop_state_to_string(LoopState s) {
        switch (s) {
            case LoopState::Running: return "running";
            case LoopState::WaitingForUser: return "waiting_for_user";
            case LoopState::Completed: return "completed";
            case LoopState::Failed: return "failed";
            case LoopState::Cancelled: return "cancelled";
            default: return "unknown";
        }
    }
};

} // namespace ai_decision

#endif // AI_DECISION_TYPES_HPP

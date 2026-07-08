#ifndef AI_DECISION_SEMANTIC_NAVIGATOR_HPP
#define AI_DECISION_SEMANTIC_NAVIGATOR_HPP

#include <string>
#include <vector>
#include <memory>
#include <cmath>
#include <nlohmann/json.hpp>
#include <ai_decision/semantic_map_manager.hpp>
#include <ai_decision/task_orchestrator.hpp>

namespace ai_decision {

struct NavCommand {
    std::string type;  // "relative", "object", "absolute"
    std::vector<double> target;  // [x, y, z] for relative/absolute
    std::string object_id;  // Only for type="object"
    
    static NavCommand from_json(const nlohmann::json& j) {
        NavCommand cmd;
        if (j.contains("type")) {
            cmd.type = j["type"].get<std::string>();
        }
        if (j.contains("target")) {
            if (j["target"].is_array()) {
                for (const auto& val : j["target"]) {
                    cmd.target.push_back(val.get<double>());
                }
            } else if (j["target"].is_string()) {
                cmd.object_id = j["target"].get<std::string>();
            }
        }
        return cmd;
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

struct NavGoal {
    double x{0.0};  // Relative x in meters
    double y{0.0};  // Relative y in meters
    double z{0.0};  // Rotation in degrees (or z for 3D)
    bool valid{false};
    std::string error_message;
    std::string target_frame{"map"};
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["x"] = x;
        j["y"] = y;
        j["z"] = z;
        j["valid"] = valid;
        j["target_frame"] = target_frame;
        if (!error_message.empty()) {
            j["error_message"] = error_message;
        }
        return j;
    }
};

class SemanticNavigator {
public:
    using NavGoalCallback = std::function<void(const NavGoal&)>;
    
    struct Config {
        double safety_distance{0.3};
        std::string default_nav_type{"relative"};
    };
    
    explicit SemanticNavigator(SemanticMapManager& semantic_map)
        : semantic_map_(semantic_map) {}
    
    SemanticNavigator(SemanticMapManager& semantic_map, const Config& config)
        : semantic_map_(semantic_map), config_(config) {}
    
    NavGoal execute_nav_command(const NavCommand& command,
                                double robot_x = 0.0, 
                                double robot_y = 0.0,
                                double robot_z = 0.0,
                                double robot_yaw = 0.0) {
        NavGoal goal;
        
        if (command.type == "relative") {
            goal = handle_relative_nav(command);
        } else if (command.type == "object") {
            goal = handle_object_nav(command, robot_x, robot_y, robot_z, robot_yaw);
        } else if (command.type == "absolute") {
            goal = handle_absolute_nav(command, robot_x, robot_y, robot_z);
        } else {
            goal.valid = false;
            goal.error_message = "Unknown nav type: " + command.type;
        }
        
        if (nav_goal_callback_) {
            nav_goal_callback_(goal);
        }
        
        return goal;
    }
    
    NavGoal handle_relative_nav(const NavCommand& command) {
        NavGoal goal;
        goal.target_frame = "base_link";
        
        if (command.target.size() < 2) {
            goal.valid = false;
            goal.error_message = "Relative nav requires target [x, y, z]";
            return goal;
        }
        
        goal.x = command.target[0];
        goal.y = command.target.size() > 1 ? command.target[1] : 0.0;
        goal.z = command.target.size() > 2 ? command.target[2] : 0.0;
        goal.valid = true;
        
        return goal;
    }
    
    NavGoal handle_object_nav(const NavCommand& command,
                              double robot_x, double robot_y, 
                              double /*robot_z*/,
                              double /*robot_yaw*/) {
        NavGoal goal;
        goal.target_frame = "map";
        
        if (command.object_id.empty()) {
            goal.valid = false;
            goal.error_message = "Object nav requires object_id";
            return goal;
        }
        
        auto obj = semantic_map_.get_object_by_id(command.object_id);
        
        // Fuzzy matching logic: if exact match fails, try to find by type prefix
        if (!obj.has_value()) {
            auto all_objects = semantic_map_.get_all_objects();
            double min_dist = std::numeric_limits<double>::max();
            std::string best_match_id;
            
            for (const auto& candidate : all_objects) {
                // Check if candidate type contains command.object_id (e.g. "chair" in "chair_1")
                // Or if candidate id contains command.object_id
                if (candidate.type.find(command.object_id) != std::string::npos || 
                    candidate.id.find(command.object_id) != std::string::npos) {
                    
                    double dx = candidate.position_x - robot_x;
                    double dy = candidate.position_y - robot_y;
                    double dist = std::sqrt(dx*dx + dy*dy);
                    
                    if (dist < min_dist) {
                        min_dist = dist;
                        best_match_id = candidate.id;
                    }
                }
            }
            
            if (!best_match_id.empty()) {
                obj = semantic_map_.get_object_by_id(best_match_id);
            }
        }
        
        if (!obj.has_value()) {
            goal.valid = false;
            goal.error_message = "Object not found: " + command.object_id;
            return goal;
        }
        
        double target_x = obj->position_x;
        double target_y = obj->position_y;
        
        double safe_x, safe_y;
        compute_safe_distance_to_object(target_x, target_y, robot_x, robot_y, 
                                        safe_x, safe_y);
        
        // FIX: Return absolute coordinates for map frame
        goal.x = safe_x;
        goal.y = safe_y;
        goal.z = 0.0;
        goal.valid = true;
        
        return goal;
    }
    
    NavGoal handle_absolute_nav(const NavCommand& command,
                                double robot_x, double robot_y, 
                                double /*robot_z*/) {
        NavGoal goal;
        goal.target_frame = "map";
        
        if (command.target.size() < 2) {
            goal.valid = false;
            goal.error_message = "Absolute nav requires target [x, y, z]";
            return goal;
        }
        
        double target_x = command.target[0];
        double target_y = command.target.size() > 1 ? command.target[1] : 0.0;
        double target_z = command.target.size() > 2 ? command.target[2] : 0.0;
        
        // FIX: Return absolute coordinates for map frame
        goal.x = target_x;
        goal.y = target_y;
        goal.z = target_z;
        goal.valid = true;
        
        return goal;
    }
    
    void compute_safe_distance_to_object(double obj_x, double obj_y,
                                         double robot_x, double robot_y,
                                         double& safe_x, double& safe_y) const {
        double dx = obj_x - robot_x;
        double dy = obj_y - robot_y;
        double distance = std::sqrt(dx*dx + dy*dy);
        
        if (distance > config_.safety_distance) {
            double scale = (distance - config_.safety_distance) / distance;
            safe_x = robot_x + dx * scale;
            safe_y = robot_y + dy * scale;
        } else {
            safe_x = obj_x;
            safe_y = obj_y;
        }
    }
    
    void set_nav_goal_callback(NavGoalCallback callback) {
        nav_goal_callback_ = std::move(callback);
    }
    
    void set_safety_distance(double distance) {
        config_.safety_distance = distance;
    }
    
    double get_safety_distance() const {
        return config_.safety_distance;
    }
    
    const Config& get_config() const {
        return config_;
    }

private:
    SemanticMapManager& semantic_map_;
    Config config_;
    NavGoalCallback nav_goal_callback_;
};

} // namespace ai_decision

#endif // AI_DECISION_SEMANTIC_NAVIGATOR_HPP

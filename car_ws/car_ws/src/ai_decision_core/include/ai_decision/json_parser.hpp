#ifndef AI_DECISION_JSON_PARSER_HPP
#define AI_DECISION_JSON_PARSER_HPP

#include <ai_decision/types.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <iostream>

namespace ai_decision {

class JsonParser {
public:
    static Action parse_action(const std::string& json_str) {
        Action action;
        
        try {
            nlohmann::json j = nlohmann::json::parse(json_str);
            
            if (j.contains("Thought")) {
                action.thought = j["Thought"].get<std::string>();
            } else if (j.contains("thought")) {
                action.thought = j["thought"].get<std::string>();
            }
            
            std::string action_name;
            nlohmann::json args;
            
            // 支持两种格式
            if (j.contains("Command")) {
                action_name = j["Command"].value("name", "");
                args = j["Command"].value("args", nlohmann::json::object());
            } else if (j.contains("action")) {
                action_name = j["action"].get<std::string>();
                args = j.value("params", nlohmann::json::object());
            } else if (j.contains("name")) {
                action_name = j["name"].get<std::string>();
                args = j.value("args", nlohmann::json::object());
            }
            
            action.type = Action::string_to_action_type(action_name);
            action.params = parse_params(action.type, args);
            
        } catch (const std::exception& e) {
            std::cerr << "[ERROR] JSON parse error: " << e.what() << std::endl;
            action.type = ActionType::Unknown;
        }
        
        return action;
    }
    
    static ActionParams parse_params(ActionType type, const nlohmann::json& args) {
        switch (type) {
            case ActionType::Goto: {
                GotoParams params;
                
                if (args.contains("target")) {
                    params.target_type = GotoParams::TargetType::Object;
                    params.target_object = args["target"].get<std::string>();
                } else if (args.contains("distance") || args.contains("angle")) {
                    params.target_type = GotoParams::TargetType::RelativeCoord;
                    params.relative_distance = args.value("distance", 0.0f);
                    params.relative_angle = args.value("angle", 0.0f);
                } else if (args.contains("x") || args.contains("y")) {
                    params.target_type = GotoParams::TargetType::AbsoluteCoord;
                    params.absolute_x = args.value("x", 0.0f);
                    params.absolute_y = args.value("y", 0.0f);
                }
                
                return params;
            }
            
            case ActionType::Search: {
                SearchParams params;
                params.target_object = args.value("target", "");
                params.scan_360 = args.value("scan_360", false);
                return params;
            }
            
            case ActionType::Explore: {
                ExploreParams params;
                params.target_object = args.value("target", "");
                params.selected_frontier_id = args.value("frontier_id", -1);
                return params;
            }
            
            case ActionType::Grasp: {
                GraspParams params;
                params.target_object = args.value("target", "");
                return params;
            }
            
            case ActionType::Release: {
                ReleaseParams params;
                params.target_location = args.value("location", "");
                return params;
            }
            
            case ActionType::Dialog: {
                DialogParams params;
                params.content = args.value("content", "");
                params.is_confirmation = args.value("is_confirmation", false);
                return params;
            }
            
            case ActionType::TaskComplete:
                return TaskCompleteParams{};
            
            default:
                return TaskCompleteParams{};
        }
    }
    
    static std::string extract_json_from_response(const std::string& response) {
        size_t start = response.find('{');
        if (start == std::string::npos) {
            return "{}";
        }
        
        int brace_count = 0;
        size_t end = std::string::npos;
        
        for (size_t i = start; i < response.length(); ++i) {
            if (response[i] == '{') {
                brace_count++;
            } else if (response[i] == '}') {
                brace_count--;
                if (brace_count == 0) {
                    end = i + 1;
                    break;
                }
            }
        }
        
        if (end == std::string::npos) {
            return "{}";
        }
        
        return response.substr(start, end - start);
    }
    
    static ScanResult parse_scan_result(const std::string& json_str) {
        ScanResult result;
        
        try {
            nlohmann::json j = nlohmann::json::parse(json_str);
            
            if (j.contains("detections") && j["detections"].is_array()) {
                for (const auto& det : j["detections"]) {
                    DetectedObject obj;
                    obj.id = det.value("id", det.value("label", "unknown"));
                    obj.type = det.value("label", det.value("type", ""));
                    obj.confidence = det.value("confidence", 0.0f);
                    
                    if (det.contains("distance_m")) {
                        obj.distance = det["distance_m"].get<float>();
                    }
                    if (det.contains("angle_deg")) {
                        obj.angle = det["angle_deg"].get<float>();
                    }
                    if (det.contains("robot_frame")) {
                        obj.distance = det["robot_frame"].value("x", 0.0f);
                    }
                    
                    result.objects.push_back(obj);
                }
            }
            
            if (j.contains("objects") && j["objects"].is_array()) {
                for (const auto& obj : j["objects"]) {
                    DetectedObject det;
                    det.type = obj.value("type", obj.value("label", ""));
                    det.confidence = obj.value("confidence", 0.0f);
                    result.objects.push_back(det);
                }
            }
            
            result.raw_description = j.value("description", "");
            
        } catch (const std::exception& e) {
            std::cerr << "[ERROR] Scan result parse error: " << e.what() << std::endl;
        }
        
        return result;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_JSON_PARSER_HPP

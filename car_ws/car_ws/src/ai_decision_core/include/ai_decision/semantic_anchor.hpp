#ifndef AI_DECISION_SEMANTIC_ANCHOR_HPP
#define AI_DECISION_SEMANTIC_ANCHOR_HPP

#include <string>
#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>

namespace ai_decision {

struct SemanticAnchor {
    std::string id;
    std::string type;
    
    double position_x{0.0};
    double position_y{0.0};
    double position_z{0.0};
    
    double confidence{0.0};
    double initial_confidence{0.0};
    
    std::chrono::system_clock::time_point created_time;
    std::chrono::system_clock::time_point last_seen_time;
    std::chrono::system_clock::time_point last_checked_time;
    
    int observation_count{0};
    int missed_count{0};
    
    double bbox_width{0.0};
    double bbox_height{0.0};
    
    std::string description;
    
    double distance_to(const SemanticAnchor& other) const {
        double dx = position_x - other.position_x;
        double dy = position_y - other.position_y;
        double dz = position_z - other.position_z;
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    }
    
    double distance_to(double x, double y, double z = 0.0) const {
        double dx = position_x - x;
        double dy = position_y - y;
        double dz = position_z - z;
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    }
    
    double age_seconds() const {
        auto now = std::chrono::system_clock::now();
        return std::chrono::duration<double>(now - created_time).count();
    }
    
    double seconds_since_last_seen() const {
        auto now = std::chrono::system_clock::now();
        return std::chrono::duration<double>(now - last_seen_time).count();
    }
    
    void update_position(double new_x, double new_y, double new_z, double new_confidence) {
        double alpha = 0.3;
        position_x = alpha * new_x + (1.0 - alpha) * position_x;
        position_y = alpha * new_y + (1.0 - alpha) * position_y;
        position_z = alpha * new_z + (1.0 - alpha) * position_z;
        
        confidence = std::min(1.0, confidence + 0.1);
        last_seen_time = std::chrono::system_clock::now();
        observation_count++;
        missed_count = 0;
    }
    
    void apply_confidence_decay(double decay_rate = 0.1) {
        confidence -= decay_rate;
        missed_count++;
        last_checked_time = std::chrono::system_clock::now();
    }
    
    bool should_remove(double min_confidence = 0.3) const {
        return confidence < min_confidence;
    }
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["id"] = id;
        j["type"] = type;
        j["position_x"] = position_x;
        j["position_y"] = position_y;
        j["position_z"] = position_z;
        j["confidence"] = confidence;
        j["observation_count"] = observation_count;
        j["missed_count"] = missed_count;
        j["description"] = description;
        return j;
    }
    
    static SemanticAnchor from_json(const nlohmann::json& j) {
        SemanticAnchor anchor;
        if (j.contains("id")) anchor.id = j["id"].get<std::string>();
        if (j.contains("type")) anchor.type = j["type"].get<std::string>();
        if (j.contains("position_x")) anchor.position_x = j["position_x"].get<double>();
        if (j.contains("position_y")) anchor.position_y = j["position_y"].get<double>();
        if (j.contains("position_z")) anchor.position_z = j["position_z"].get<double>();
        if (j.contains("confidence")) anchor.confidence = j["confidence"].get<double>();
        if (j.contains("description")) anchor.description = j["description"].get<std::string>();
        anchor.created_time = std::chrono::system_clock::now();
        anchor.last_seen_time = anchor.created_time;
        anchor.last_checked_time = anchor.created_time;
        return anchor;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_SEMANTIC_ANCHOR_HPP

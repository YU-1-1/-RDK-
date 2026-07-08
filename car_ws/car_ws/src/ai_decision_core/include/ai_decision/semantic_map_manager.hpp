#ifndef AI_DECISION_SEMANTIC_MAP_MANAGER_HPP
#define AI_DECISION_SEMANTIC_MAP_MANAGER_HPP

#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <chrono>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <optional>
#include <nlohmann/json.hpp>

namespace ai_decision {

struct SemanticObject {
    std::string id;
    std::string type;
    double position_x{0.0};
    double position_y{0.0};
    double position_z{0.0};
    double confidence{0.0};
    std::string last_seen;
    std::string description;
    
    double distance_to(const SemanticObject& other) const {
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
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["id"] = id;
        j["type"] = type;
        j["position_x"] = position_x;
        j["position_y"] = position_y;
        j["position_z"] = position_z;
        j["confidence"] = confidence;
        j["last_seen"] = last_seen;
        j["description"] = description;
        return j;
    }
    
    static SemanticObject from_json(const nlohmann::json& j) {
        SemanticObject obj;
        if (j.contains("id")) obj.id = j["id"].get<std::string>();
        if (j.contains("type")) obj.type = j["type"].get<std::string>();
        if (j.contains("position_x")) obj.position_x = j["position_x"].get<double>();
        if (j.contains("position_y")) obj.position_y = j["position_y"].get<double>();
        if (j.contains("position_z")) obj.position_z = j["position_z"].get<double>();
        if (j.contains("confidence")) obj.confidence = j["confidence"].get<double>();
        if (j.contains("last_seen")) obj.last_seen = j["last_seen"].get<std::string>();
        if (j.contains("description")) obj.description = j["description"].get<std::string>();
        return obj;
    }
};

struct DetectionResult {
    std::string type;
    std::string position_description;  // "left", "right", "center", etc.
    std::string distance_description;  // "near", "far", "2.5m", etc.
    double confidence{0.0};
    double relative_x{0.0};  // Relative to robot
    double relative_y{0.0};
    double relative_z{0.0};
    std::string description;
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["type"] = type;
        j["position_description"] = position_description;
        j["distance_description"] = distance_description;
        j["confidence"] = confidence;
        j["relative_x"] = relative_x;
        j["relative_y"] = relative_y;
        j["relative_z"] = relative_z;
        j["description"] = description;
        return j;
    }
};

class SemanticMapManager {
public:
    struct Config {
        double object_merge_distance{0.5};
        double max_object_age_sec{300.0};
        double min_confidence{0.5};
        int cleanup_interval_sec{60};
    };
    
    SemanticMapManager() = default;
    explicit SemanticMapManager(const Config& config) : config_(config) {}
    
    std::string add_object(const DetectionResult& detection, 
                          double robot_x, double robot_y, double robot_z,
                          double robot_yaw = 0.0) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        double map_x = robot_x + detection.relative_x * std::cos(robot_yaw) 
                      - detection.relative_y * std::sin(robot_yaw);
        double map_y = robot_y + detection.relative_x * std::sin(robot_yaw) 
                      + detection.relative_y * std::cos(robot_yaw);
        double map_z = robot_z + detection.relative_z;
        
        std::string existing_id = find_nearby_same_type(detection.type, map_x, map_y, map_z);
        
        if (!existing_id.empty()) {
            update_object_unlocked(existing_id, map_x, map_y, map_z, detection.confidence);
            return existing_id;
        }
        
        std::string new_id = generate_object_id(detection.type);
        
        SemanticObject obj;
        obj.id = new_id;
        obj.type = detection.type;
        obj.position_x = map_x;
        obj.position_y = map_y;
        obj.position_z = map_z;
        obj.confidence = detection.confidence;
        obj.last_seen = get_current_timestamp();
        obj.description = detection.description;
        
        object_registry_[new_id] = obj;
        
        return new_id;
    }
    
    std::string add_object(const SemanticObject& obj) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::string existing_id = find_nearby_same_type(obj.type, obj.position_x, obj.position_y, obj.position_z);
        
        if (!existing_id.empty()) {
            update_object_unlocked(existing_id, obj.position_x, obj.position_y, obj.position_z, obj.confidence);
            return existing_id;
        }
        
        std::string new_id = obj.id.empty() ? generate_object_id(obj.type) : obj.id;
        object_registry_[new_id] = obj;
        object_registry_[new_id].id = new_id;
        object_registry_[new_id].last_seen = get_current_timestamp();
        
        return new_id;
    }
    
    void update_object(const std::string& id, double x, double y, double z, double confidence = 1.0) {
        std::lock_guard<std::mutex> lock(mutex_);
        update_object_unlocked(id, x, y, z, confidence);
    }
    
    std::vector<SemanticObject> get_objects_by_type(const std::string& type) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<SemanticObject> result;
        for (const auto& [id, obj] : object_registry_) {
            if (obj.type == type) {
                result.push_back(obj);
            }
        }
        return result;
    }
    
    std::optional<SemanticObject> get_object_by_id(const std::string& id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto it = object_registry_.find(id);
        if (it != object_registry_.end()) {
            return it->second;
        }
        return std::nullopt;
    }
    
    std::vector<SemanticObject> get_nearby_objects(double x, double y, double z, double radius) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<SemanticObject> result;
        for (const auto& [id, obj] : object_registry_) {
            if (obj.distance_to(x, y, z) <= radius) {
                result.push_back(obj);
            }
        }
        return result;
    }
    
    std::string get_semantic_context() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::ostringstream oss;
        oss << "当前语义地图状态：\n";
        oss << "- 检测到的物体总数：" << object_registry_.size() << "\n";
        
        if (!object_registry_.empty()) {
            oss << "- 物体列表：\n";
            int index = 1;
            for (const auto& [id, obj] : object_registry_) {
                oss << "  " << index << ". " << obj.type 
                    << " (ID: " << obj.id << ")"
                    << " - 位置: (" << std::fixed << std::setprecision(2)
                    << obj.position_x << ", " << obj.position_y << ", " << obj.position_z << ")"
                    << " - 置信度: " << obj.confidence
                    << " - 最后检测: " << obj.last_seen << "\n";
                index++;
            }
        }
        
        oss << "\n坐标系说明：\n";
        oss << "- 所有物体位置都在Map坐标系下\n";
        oss << "- LLM输出的绝对坐标应使用Map坐标系\n";
        oss << "- 使用nav_to(type=\"object\", target=\"物体ID\")可以导航到物体\n";
        
        return oss.str();
    }
    
    nlohmann::json get_semantic_context_json() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        nlohmann::json j;
        j["total_objects"] = object_registry_.size();
        
        nlohmann::json objects = nlohmann::json::array();
        for (const auto& [id, obj] : object_registry_) {
            objects.push_back(obj.to_json());
        }
        j["objects"] = objects;
        j["timestamp"] = get_current_timestamp();
        
        return j;
    }
    
    void cleanup_old_objects(double max_age_sec = 0.0) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        if (max_age_sec <= 0.0) {
            max_age_sec = config_.max_object_age_sec;
        }
        
        auto now = std::chrono::system_clock::now();
        
        std::vector<std::string> to_remove;
        for (const auto& [id, obj] : object_registry_) {
            std::tm tm = {};
            std::istringstream ss(obj.last_seen);
            ss >> std::get_time(&tm, "%Y-%m-%dT%H:%M:%S");
            if (ss.fail()) continue;
            
            auto obj_time = std::chrono::system_clock::from_time_t(std::mktime(&tm));
            auto age = std::chrono::duration<double>(now - obj_time).count();
            
            if (age > max_age_sec) {
                to_remove.push_back(id);
            }
        }
        
        for (const auto& id : to_remove) {
            object_registry_.erase(id);
        }
    }
    
    size_t get_object_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return object_registry_.size();
    }
    
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        object_registry_.clear();
    }
    
    std::vector<SemanticObject> get_all_objects() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<SemanticObject> result;
        for (const auto& [id, obj] : object_registry_) {
            result.push_back(obj);
        }
        return result;
    }
    
    bool remove_object(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto it = object_registry_.find(id);
        if (it != object_registry_.end()) {
            object_registry_.erase(it);
            return true;
        }
        return false;
    }
    
    void set_object_merge_distance(double distance) {
        config_.object_merge_distance = distance;
    }
    
    double get_object_merge_distance() const {
        return config_.object_merge_distance;
    }

private:
    std::map<std::string, SemanticObject> object_registry_;
    Config config_;
    mutable std::mutex mutex_;
    int object_counter_{0};
    
    std::string find_nearby_same_type(const std::string& type, double x, double y, double z) const {
        for (const auto& [id, obj] : object_registry_) {
            if (obj.type == type) {
                double dist = obj.distance_to(x, y, z);
                if (dist < config_.object_merge_distance) {
                    return id;
                }
            }
        }
        return "";
    }
    
    void update_object_unlocked(const std::string& id, double x, double y, double z, double confidence) {
        auto it = object_registry_.find(id);
        if (it != object_registry_.end()) {
            it->second.position_x = x;
            it->second.position_y = y;
            it->second.position_z = z;
            it->second.confidence = std::max(it->second.confidence, confidence);
            it->second.last_seen = get_current_timestamp();
        }
    }
    
    std::string generate_object_id(const std::string& type) {
        object_counter_++;
        std::ostringstream oss;
        auto now = std::chrono::system_clock::now();
        auto now_time_t = std::chrono::system_clock::to_time_t(now);
        oss << type << "_" << std::put_time(std::localtime(&now_time_t), "%Y%m%d_%H%M%S") 
            << "_" << object_counter_;
        return oss.str();
    }
    
    std::string get_current_timestamp() const {
        auto now = std::chrono::system_clock::now();
        auto now_time_t = std::chrono::system_clock::to_time_t(now);
        std::ostringstream oss;
        oss << std::put_time(std::localtime(&now_time_t), "%Y-%m-%dT%H:%M:%S");
        return oss.str();
    }
};

} // namespace ai_decision

#endif // AI_DECISION_SEMANTIC_MAP_MANAGER_HPP

#ifndef AI_DECISION_SEMANTIC_MAP_MANAGER_V2_HPP
#define AI_DECISION_SEMANTIC_MAP_MANAGER_V2_HPP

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
#include <ai_decision/semantic_anchor.hpp>
#include <ai_decision/coverage_layer.hpp>

namespace ai_decision {

class SemanticMapManagerV2 {
public:
    struct Config {
        double object_merge_distance{0.5};
        double max_object_age_sec{300.0};
        double min_confidence{0.3};
        double confidence_decay_rate{0.1};
        double confidence_boost_rate{0.15};
        int max_missed_count{3};
        int cleanup_interval_sec{60};
        bool enable_confidence_decay{true};
    };
    
    SemanticMapManagerV2() : config_{} {}
    
    explicit SemanticMapManagerV2(const Config& config) : config_(config) {}
    
    std::string add_detection(
        const std::string& type,
        double map_x, double map_y, double map_z,
        double confidence,
        const std::string& description = "") {
        
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::string existing_id = find_nearby_same_type(type, map_x, map_y, map_z);
        
        if (!existing_id.empty()) {
            update_existing_anchor(existing_id, map_x, map_y, map_z, confidence);
            return existing_id;
        }
        
        std::string new_id = generate_object_id(type);
        
        SemanticAnchor anchor;
        anchor.id = new_id;
        anchor.type = type;
        anchor.position_x = map_x;
        anchor.position_y = map_y;
        anchor.position_z = map_z;
        anchor.confidence = confidence;
        anchor.initial_confidence = confidence;
        anchor.created_time = std::chrono::system_clock::now();
        anchor.last_seen_time = anchor.created_time;
        anchor.last_checked_time = anchor.created_time;
        anchor.observation_count = 1;
        anchor.description = description;
        
        anchor_registry_[new_id] = anchor;
        
        return new_id;
    }
    
    void check_frustum_coverage(const CameraFrustum& frustum, CoverageLayer* coverage_layer = nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        for (auto& [id, anchor] : anchor_registry_) {
            if (is_in_frustum(anchor, frustum)) {
                anchor.last_checked_time = std::chrono::system_clock::now();
            }
        }
    }
    
    void apply_confidence_decay_for_unseen(const CameraFrustum& frustum) {
        if (!config_.enable_confidence_decay) return;
        
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<std::string> to_remove;
        
        for (auto& [id, anchor] : anchor_registry_) {
            if (is_in_frustum(anchor, frustum)) {
                anchor.apply_confidence_decay(config_.confidence_decay_rate);
                
                if (anchor.should_remove(config_.min_confidence)) {
                    to_remove.push_back(id);
                }
            }
        }
        
        for (const auto& id : to_remove) {
            anchor_registry_.erase(id);
        }
    }
    
    void cleanup_old_objects() {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto now = std::chrono::system_clock::now();
        std::vector<std::string> to_remove;
        
        for (const auto& [id, anchor] : anchor_registry_) {
            double age = anchor.age_seconds();
            if (age > config_.max_object_age_sec || anchor.should_remove(config_.min_confidence)) {
                to_remove.push_back(id);
            }
        }
        
        for (const auto& id : to_remove) {
            anchor_registry_.erase(id);
        }
    }
    
    std::vector<SemanticAnchor> get_objects_by_type(const std::string& type) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<SemanticAnchor> result;
        for (const auto& [id, anchor] : anchor_registry_) {
            if (anchor.type == type) {
                result.push_back(anchor);
            }
        }
        return result;
    }
    
    std::optional<SemanticAnchor> get_object_by_id(const std::string& id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto it = anchor_registry_.find(id);
        if (it != anchor_registry_.end()) {
            return it->second;
        }
        return std::nullopt;
    }
    
    std::vector<SemanticAnchor> get_nearby_objects(double x, double y, double z, double radius) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<SemanticAnchor> result;
        for (const auto& [id, anchor] : anchor_registry_) {
            if (anchor.distance_to(x, y, z) <= radius) {
                result.push_back(anchor);
            }
        }
        return result;
    }
    
    std::vector<SemanticAnchor> get_all_objects() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::vector<SemanticAnchor> result;
        for (const auto& [id, anchor] : anchor_registry_) {
            result.push_back(anchor);
        }
        return result;
    }
    
    std::string get_semantic_context() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::ostringstream oss;
        oss << "当前语义地图状态：\n";
        oss << "- 检测到的物体总数：" << anchor_registry_.size() << "\n";
        
        std::map<std::string, int> type_counts;
        for (const auto& [id, anchor] : anchor_registry_) {
            type_counts[anchor.type]++;
        }
        
        if (!type_counts.empty()) {
            oss << "- 物体类型统计：\n";
            for (const auto& [type, count] : type_counts) {
                oss << "  - " << type << ": " << count << " 个\n";
            }
        }
        
        if (!anchor_registry_.empty()) {
            oss << "- 物体详细列表：\n";
            int index = 1;
            for (const auto& [id, anchor] : anchor_registry_) {
                oss << "  " << index << ". " << anchor.type 
                    << " (ID: " << anchor.id << ")"
                    << " - 位置: (" << std::fixed << std::setprecision(2)
                    << anchor.position_x << ", " << anchor.position_y << ", " << anchor.position_z << ")"
                    << " - 置信度: " << std::setprecision(2) << anchor.confidence
                    << " - 观测次数: " << anchor.observation_count
                    << " - 最后检测: " << format_time(anchor.last_seen_time) << "\n";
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
        j["total_objects"] = anchor_registry_.size();
        
        nlohmann::json objects = nlohmann::json::array();
        for (const auto& [id, anchor] : anchor_registry_) {
            objects.push_back(anchor.to_json());
        }
        j["objects"] = objects;
        j["timestamp"] = get_current_timestamp();
        
        std::map<std::string, int> type_counts;
        for (const auto& [id, anchor] : anchor_registry_) {
            type_counts[anchor.type]++;
        }
        
        nlohmann::json type_stats = nlohmann::json::object();
        for (const auto& [type, count] : type_counts) {
            type_stats[type] = count;
        }
        j["type_statistics"] = type_stats;
        
        return j;
    }
    
    nlohmann::json get_environment_report(const CoverageLayer& coverage_layer) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        nlohmann::json report;
        
        report["semantic_map"] = get_semantic_context_json();
        report["coverage"] = coverage_layer.get_statistics();
        
        std::map<std::string, int> type_counts;
        for (const auto& [id, anchor] : anchor_registry_) {
            type_counts[anchor.type]++;
        }
        
        report["object_types"] = nlohmann::json::array();
        for (const auto& [type, count] : type_counts) {
            nlohmann::json type_entry;
            type_entry["type"] = type;
            type_entry["count"] = count;
            report["object_types"].push_back(type_entry);
        }
        
        report["timestamp"] = get_current_timestamp();
        
        return report;
    }
    
    size_t get_object_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return anchor_registry_.size();
    }
    
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        anchor_registry_.clear();
    }
    
    bool remove_object(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto it = anchor_registry_.find(id);
        if (it != anchor_registry_.end()) {
            anchor_registry_.erase(it);
            return true;
        }
        return false;
    }
    
    void set_config(const Config& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;
    }
    
    Config get_config() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return config_;
    }

private:
    std::map<std::string, SemanticAnchor> anchor_registry_;
    Config config_;
    mutable std::mutex mutex_;
    int object_counter_{0};
    
    std::string find_nearby_same_type(const std::string& type, double x, double y, double z) const {
        for (const auto& [id, anchor] : anchor_registry_) {
            if (anchor.type == type) {
                double dist = anchor.distance_to(x, y, z);
                if (dist < config_.object_merge_distance) {
                    return id;
                }
            }
        }
        return "";
    }
    
    void update_existing_anchor(const std::string& id, double x, double y, double z, double confidence) {
        auto it = anchor_registry_.find(id);
        if (it != anchor_registry_.end()) {
            it->second.update_position(x, y, z, confidence);
            it->second.confidence = std::min(1.0, it->second.confidence + config_.confidence_boost_rate);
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
    
    std::string format_time(const std::chrono::system_clock::time_point& time) const {
        auto time_t = std::chrono::system_clock::to_time_t(time);
        std::ostringstream oss;
        oss << std::put_time(std::localtime(&time_t), "%Y-%m-%dT%H:%M:%S");
        return oss.str();
    }
    
    bool is_in_frustum(const SemanticAnchor& anchor, const CameraFrustum& frustum) const {
        double dx = anchor.position_x - frustum.origin_x;
        double dy = anchor.position_y - frustum.origin_y;
        
        double distance = std::sqrt(dx*dx + dy*dy);
        
        if (distance < frustum.near_plane || distance > frustum.far_plane) {
            return false;
        }
        
        double angle_to_point = std::atan2(dy, dx);
        double relative_angle = angle_to_point - frustum.yaw;
        
        while (relative_angle > M_PI) relative_angle -= 2.0 * M_PI;
        while (relative_angle < -M_PI) relative_angle += 2.0 * M_PI;
        
        double half_h_fov = frustum.horizontal_fov / 2.0;
        
        if (std::abs(relative_angle) > half_h_fov) {
            return false;
        }
        
        if (anchor.position_z < frustum.min_height || anchor.position_z > frustum.max_height) {
            return false;
        }
        
        return true;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_SEMANTIC_MAP_MANAGER_V2_HPP

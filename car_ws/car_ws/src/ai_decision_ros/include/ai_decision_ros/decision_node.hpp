#ifndef AI_DECISION_ROS_DECISION_NODE_HPP
#define AI_DECISION_ROS_DECISION_NODE_HPP

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/map_meta_data.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <ai_decision/llm_service.hpp>
#include <ai_decision/vision_processor.hpp>
#include <ai_decision/json_parser.hpp>
#include <ai_decision/config.hpp>

using namespace ai_decision;

#include <ai_decision_msgs/msg/task_status.hpp>
#include <ai_decision_msgs/msg/nav_result.hpp>
#include <ai_decision_msgs/msg/coverage_grid.hpp>
#include <ai_decision_msgs/msg/semantic_map.hpp>
#include <ai_decision_msgs/msg/semantic_object.hpp>
#include <std_msgs/msg/empty.hpp>

#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include <memory>
#include <map>
#include <vector>
#include <iostream>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <limits>

namespace ai_decision_ros {

constexpr float COVERAGE_MAX_RAY_DISTANCE = 8.0f;
constexpr float COVERAGE_CAMERA_FOV = 60.0f;
constexpr float COVERAGE_THRESHOLD = 0.95f;

struct SemanticObject {
    std::string id;
    std::string type;
    float world_x{0.0f};
    float world_y{0.0f};
    float world_yaw{0.0f};
    float confidence{0.0f};
    int detection_count{1};
    bool verified{false};
    bool masked{false};
    float near_distance{0.0f};
    float far_distance{0.0f};
    float depth_span{0.0f};
};

struct VisualFrontier {
    int id;
    float center_x;
    float center_y;
    float direction_deg;
    std::string description;
    std::string nearby_object_type;
    float nearby_object_distance;
    std::vector<std::pair<int, int>> cells;
};

class CoverageLayer {
public:
    CoverageLayer() : initialized_(false), resolution_(0.05f), origin_x_(0.0f), origin_y_(0.0f) {}
    
    void initialize_from_map(const nav_msgs::msg::OccupancyGrid& map) {
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        
        resolution_ = map.info.resolution;
        width_ = map.info.width;
        height_ = map.info.height;
        origin_x_ = map.info.origin.position.x;
        origin_y_ = map.info.origin.position.y;
        
        coverage_data_.assign(width_ * height_, -1);
        slam_map_ = map.data;
        
        initialized_ = true;
        RCLCPP_INFO(rclcpp::get_logger("CoverageLayer"), 
                   "Initialized: %dx%d, resolution=%.3f, origin=(%.2f, %.2f)",
                   width_, height_, resolution_, origin_x_, origin_y_);
    }
    
    void update_from_scan(float robot_x, float robot_y, float robot_yaw_deg) {
        if (!initialized_) {
            RCLCPP_WARN(rclcpp::get_logger("CoverageLayer"), "Not initialized, skip update");
            return;
        }
        
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        
        float robot_yaw_rad = robot_yaw_deg * M_PI / 180.0f;
        float half_fov_rad = (COVERAGE_CAMERA_FOV / 2.0f) * M_PI / 180.0f;
        
        int ray_count = static_cast<int>(COVERAGE_CAMERA_FOV);
        float angle_step = COVERAGE_CAMERA_FOV / ray_count;
        
        for (int i = 0; i < ray_count; ++i) {
            float angle_offset = -half_fov_rad + (i * angle_step * M_PI / 180.0f);
            float ray_angle = robot_yaw_rad + angle_offset;
            
            cast_ray(robot_x, robot_y, ray_angle);
        }
        
        RCLCPP_DEBUG(rclcpp::get_logger("CoverageLayer"), 
                    "Updated coverage from scan at (%.2f, %.2f), yaw=%.1f",
                    robot_x, robot_y, robot_yaw_deg);
    }
    
    std::vector<VisualFrontier> detect_frontiers(const std::map<std::string, SemanticObject>& semantic_objects) {
        std::vector<VisualFrontier> frontiers;
        if (!initialized_) return frontiers;
        
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        
        std::vector<std::vector<std::pair<int, int>>> frontier_clusters;
        std::vector<bool> visited(width_ * height_, false);
        
        for (int y = 1; y < height_ - 1; ++y) {
            for (int x = 1; x < width_ - 1; ++x) {
                int idx = y * width_ + x;
                
                if (visited[idx]) continue;
                
                if (is_frontier_cell(x, y)) {
                    std::vector<std::pair<int, int>> cluster;
                    flood_fill_frontier(x, y, visited, cluster);
                    
                    if (cluster.size() >= 5) {
                        frontier_clusters.push_back(cluster);
                    }
                }
            }
        }
        
        for (size_t i = 0; i < frontier_clusters.size(); ++i) {
            VisualFrontier frontier;
            frontier.id = static_cast<int>(i);
            
            float sum_x = 0, sum_y = 0;
            for (const auto& cell : frontier_clusters[i]) {
                sum_x += cell.first;
                sum_y += cell.second;
            }
            int center_cell_x = static_cast<int>(sum_x / frontier_clusters[i].size());
            int center_cell_y = static_cast<int>(sum_y / frontier_clusters[i].size());
            
            frontier.center_x = cell_to_world_x(center_cell_x);
            frontier.center_y = cell_to_world_y(center_cell_y);
            frontier.cells = frontier_clusters[i];
            
            find_nearby_object(frontier, semantic_objects);
            
            frontiers.push_back(frontier);
        }
        
        std::sort(frontiers.begin(), frontiers.end(), 
                  [](const VisualFrontier& a, const VisualFrontier& b) {
                      return a.nearby_object_distance < b.nearby_object_distance;
                  });
        
        RCLCPP_INFO(rclcpp::get_logger("CoverageLayer"), 
                   "Detected %zu frontiers", frontiers.size());
        
        return frontiers;
    }
    
    float get_coverage_percentage() {
        if (!initialized_) return 0.0f;
        
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        return calculate_coverage_percentage_internal();
    }
    
    ai_decision_msgs::msg::CoverageGrid get_coverage_grid_msg() {
        ai_decision_msgs::msg::CoverageGrid msg;
        
        if (!initialized_) return msg;
        
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        
        msg.header.frame_id = "map";
        
        msg.info.resolution = resolution_;
        msg.info.width = width_;
        msg.info.height = height_;
        msg.info.origin.position.x = origin_x_;
        msg.info.origin.position.y = origin_y_;
        msg.info.origin.position.z = 0.0;
        msg.info.origin.orientation.w = 1.0;
        
        msg.data.assign(coverage_data_.begin(), coverage_data_.end());
        msg.total_cells = static_cast<int>(slam_map_.size());
        
        int covered = 0, unknown = 0;
        for (int val : coverage_data_) {
            if (val >= 0) covered++;
            else unknown++;
        }
        msg.covered_cells = covered;
        msg.unknown_cells = unknown;
        msg.coverage_percentage = calculate_coverage_percentage_internal();
        
        return msg;
    }
    
    nav_msgs::msg::OccupancyGrid get_occupancy_grid_msg() {
        nav_msgs::msg::OccupancyGrid msg;
        
        if (!initialized_) return msg;
        
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        
        msg.header.frame_id = "map";
        
        msg.info.resolution = resolution_;
        msg.info.width = width_;
        msg.info.height = height_;
        msg.info.origin.position.x = origin_x_;
        msg.info.origin.position.y = origin_y_;
        msg.info.origin.position.z = 0.0;
        msg.info.origin.orientation.w = 1.0;
        
        msg.data.resize(width_ * height_);
        
        for (size_t i = 0; i < slam_map_.size(); ++i) {
            if (slam_map_[i] < 0 || slam_map_[i] >= 50) {
                msg.data[i] = -1;
            } else if (coverage_data_[i] >= 0) {
                msg.data[i] = 0;
            } else {
                msg.data[i] = 100;
            }
        }
        
        return msg;
    }
    
    bool is_initialized() const { return initialized_; }
    
    int getWidth() const { return width_; }
    int getHeight() const { return height_; }
    float getResolution() const { return resolution_; }

private:
    bool initialized_;
    float resolution_;
    int width_;
    int height_;
    float origin_x_;
    float origin_y_;
    
    std::vector<int8_t> slam_map_;
    std::vector<int8_t> coverage_data_;
    std::mutex coverage_mutex_;
    
    float calculate_coverage_percentage_internal() {
        int total_known = 0;
        int covered = 0;
        
        for (size_t i = 0; i < slam_map_.size(); ++i) {
            if (slam_map_[i] >= 0 && slam_map_[i] < 50) {
                total_known++;
                if (coverage_data_[i] >= 0) {
                    covered++;
                }
            }
        }
        
        return total_known > 0 ? static_cast<float>(covered) / total_known : 0.0f;
    }
    
    int world_to_cell_x(float world_x) const {
        return static_cast<int>((world_x - origin_x_) / resolution_);
    }
    
    int world_to_cell_y(float world_y) const {
        return static_cast<int>((world_y - origin_y_) / resolution_);
    }
    
    float cell_to_world_x(int cell_x) const {
        return origin_x_ + (cell_x + 0.5f) * resolution_;
    }
    
    float cell_to_world_y(int cell_y) const {
        return origin_y_ + (cell_y + 0.5f) * resolution_;
    }
    
    void cast_ray(float start_world_x, float start_world_y, float angle_rad) {
        float dx = std::cos(angle_rad) * resolution_;
        float dy = std::sin(angle_rad) * resolution_;
        
        float current_x = start_world_x;
        float current_y = start_world_y;
        float distance = 0.0f;
        
        while (distance < COVERAGE_MAX_RAY_DISTANCE) {
            int cell_x = world_to_cell_x(current_x);
            int cell_y = world_to_cell_y(current_y);
            
            if (cell_x < 0 || cell_x >= width_ || cell_y < 0 || cell_y >= height_) {
                break;
            }
            
            int idx = cell_y * width_ + cell_x;
            
            if (slam_map_[idx] > 50) {
                break;
            }
            
            if (slam_map_[idx] >= 0 && slam_map_[idx] < 50) {
                coverage_data_[idx] = 100;
            }
            
            current_x += dx;
            current_y += dy;
            distance += resolution_;
        }
    }
    
    bool is_frontier_cell(int x, int y) {
        int idx = y * width_ + x;
        
        if (coverage_data_[idx] >= 0) return false;
        
        if (slam_map_[idx] < 0 || slam_map_[idx] >= 50) return false;
        
        const int dx[] = {-1, 0, 1, 0};
        const int dy[] = {0, -1, 0, 1};
        
        for (int i = 0; i < 4; ++i) {
            int nx = x + dx[i];
            int ny = y + dy[i];
            
            if (nx >= 0 && nx < width_ && ny >= 0 && ny < height_) {
                int nidx = ny * width_ + nx;
                if (coverage_data_[nidx] >= 0) {
                    return true;
                }
            }
        }
        
        return false;
    }
    
    void flood_fill_frontier(int start_x, int start_y, std::vector<bool>& visited, 
                             std::vector<std::pair<int, int>>& cluster) {
        std::queue<std::pair<int, int>> queue;
        queue.push({start_x, start_y});
        visited[start_y * width_ + start_x] = true;
        
        const int dx[] = {-1, 0, 1, 0, -1, 1, -1, 1};
        const int dy[] = {0, -1, 0, 1, -1, -1, 1, 1};
        
        while (!queue.empty()) {
            auto [x, y] = queue.front();
            queue.pop();
            cluster.push_back({x, y});
            
            for (int i = 0; i < 8; ++i) {
                int nx = x + dx[i];
                int ny = y + dy[i];
                
                if (nx >= 0 && nx < width_ && ny >= 0 && ny < height_) {
                    int nidx = ny * width_ + nx;
                    if (!visited[nidx] && is_frontier_cell(nx, ny)) {
                        visited[nidx] = true;
                        queue.push({nx, ny});
                    }
                }
            }
        }
    }
    
    void find_nearby_object(VisualFrontier& frontier, 
                           const std::map<std::string, SemanticObject>& semantic_objects) {
        frontier.nearby_object_distance = std::numeric_limits<float>::max();
        frontier.nearby_object_type = "";
        
        for (const auto& [id, obj] : semantic_objects) {
            if (obj.masked) continue;
            
            float dist = std::sqrt(std::pow(obj.world_x - frontier.center_x, 2) + 
                                   std::pow(obj.world_y - frontier.center_y, 2));
            
            if (dist < frontier.nearby_object_distance) {
                frontier.nearby_object_distance = dist;
                frontier.nearby_object_type = obj.type;
                
                float dx = frontier.center_x - obj.world_x;
                float dy = frontier.center_y - obj.world_y;
                frontier.direction_deg = std::atan2(dy, dx) * 180.0f / M_PI;
            }
        }
        
        if (!frontier.nearby_object_type.empty()) {
            std::string direction;
            if (frontier.direction_deg > -45 && frontier.direction_deg <= 45) {
                direction = "右侧";
            } else if (frontier.direction_deg > 45 && frontier.direction_deg <= 135) {
                direction = "后方";
            } else if (frontier.direction_deg > 135 || frontier.direction_deg <= -135) {
                direction = "左侧";
            } else {
                direction = "前方";
            }
            frontier.description = frontier.nearby_object_type + "的" + direction + "未知区域";
        } else {
            frontier.description = "未知区域 #" + std::to_string(frontier.id);
        }
    }
};

class SemanticMemory {
public:
    void add_object(const DetectedObject& obj, float robot_x, float robot_y, float robot_yaw) {
        float obj_world_angle = obj.angle + robot_yaw;
        float angle_rad = obj_world_angle * M_PI / 180.0f;
        float world_x = robot_x + obj.distance * std::cos(angle_rad);
        float world_y = robot_y + obj.distance * std::sin(angle_rad);
        
        for (auto& [id, existing] : objects_) {
            float dist = std::sqrt(std::pow(existing.world_x - world_x, 2) + 
                                   std::pow(existing.world_y - world_y, 2));
            if (dist < 1.0f && existing.type.find(obj.type) != std::string::npos) {
                float total_weight = existing.detection_count + 1;
                existing.world_x = (existing.world_x * existing.detection_count + world_x) / total_weight;
                existing.world_y = (existing.world_y * existing.detection_count + world_y) / total_weight;
                existing.world_yaw = (existing.world_yaw * existing.detection_count + obj_world_angle) / total_weight;
                existing.confidence = std::max(existing.confidence, obj.confidence);
                existing.detection_count++;
                std::cout << "[INFO] Merged object " << id << " (now detected " << existing.detection_count << " times)" << std::endl;
                return;
            }
        }
        
        SemanticObject sem_obj;
        sem_obj.id = "obj_" + std::to_string(objects_.size());
        sem_obj.type = obj.type;
        sem_obj.world_x = world_x;
        sem_obj.world_y = world_y;
        sem_obj.world_yaw = obj_world_angle;
        sem_obj.confidence = obj.confidence;
        
        objects_[sem_obj.id] = sem_obj;
        std::cout << "[INFO] Added new object " << sem_obj.id << " at world(" << world_x << ", " << world_y << "), yaw=" << obj_world_angle << " deg" << std::endl;
    }
    
    SemanticObject* find_object(const std::string& type) {
        SemanticObject* best = nullptr;
        for (auto& [id, obj] : objects_) {
            if (obj.type.find(type) != std::string::npos && !obj.masked) {
                if (!best || obj.confidence > best->confidence) {
                    best = &obj;
                }
            }
        }
        return best;
    }
    
    SemanticObject* get_by_id(const std::string& id) {
        auto it = objects_.find(id);
        return it != objects_.end() ? &it->second : nullptr;
    }
    
    void mask_object(const std::string& id) {
        if (objects_.count(id)) {
            objects_[id].masked = true;
        }
    }
    
    void verify_object(const std::string& id) {
        if (objects_.count(id)) {
            objects_[id].verified = true;
        }
    }
    
    std::string format_memory() {
        if (objects_.empty()) {
            return "No objects in semantic map.";
        }
        
        std::ostringstream oss;
        oss << "Semantic Map (" << objects_.size() << " objects):\n";
        for (const auto& [id, obj] : objects_) {
            if (!obj.masked) {
                oss << "  - " << obj.type << " at world(" << std::fixed << std::setprecision(2) 
                    << obj.world_x << ", " << obj.world_y << ") yaw=" << std::setprecision(1) 
                    << obj.world_yaw << "deg conf=" << std::setprecision(2) << obj.confidence 
                    << " detected=" << obj.detection_count << "x\n";
            }
        }
        return oss.str();
    }
    
    void clear_masked() {
        for (auto& [id, obj] : objects_) {
            obj.masked = false;
        }
    }
    
    void clear() {
        objects_.clear();
    }
    
    const std::map<std::string, SemanticObject>& get_all_objects() const {
        return objects_;
    }

private:
    std::map<std::string, SemanticObject> objects_;
};

class AIDecisionNode : public rclcpp::Node {
public:
    AIDecisionNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~AIDecisionNode();

private:
    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg);
    void depth_callback(const sensor_msgs::msg::Image::SharedPtr msg);
    void instruction_callback(const std_msgs::msg::String::SharedPtr msg);
    void user_response_callback(const std_msgs::msg::String::SharedPtr msg);
    void nav_result_callback(const ai_decision_msgs::msg::NavResult::SharedPtr msg);
    void cancel_callback(const std_msgs::msg::Empty::SharedPtr msg);
    void pause_callback(const std_msgs::msg::Empty::SharedPtr msg);
    void resume_callback(const std_msgs::msg::Empty::SharedPtr msg);
    void map_callback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg);
    
    void decision_worker();
    void execute_interactive_loop(const std::string& instruction);
    
    ActionResult execute_action(const Action& action);
    ActionResult execute_goto(const Action& action);
    ActionResult execute_search(const Action& action);
    ActionResult execute_explore(const Action& action);
    ActionResult execute_dialog(const Action& action);
    ActionResult execute_grasp(const Action& action);
    ActionResult execute_release(const Action& action);
    
    void publish_nav_goal(float distance, float angle);
    void publish_task_status(const std::string& status, const std::string& action, const std::string& thought);
    bool update_robot_pose();
    void publish_coverage_visualization();
    void publish_semantic_map();
    visualization_msgs::msg::MarkerArray create_frontier_markers(const std::vector<VisualFrontier>& frontiers);
    
    bool check_system_health();
    bool check_first_instruction_health();
    bool check_vision_health();
    void report_system_status();
    
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr instruction_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr user_response_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr pause_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr resume_sub_;
    rclcpp::Subscription<ai_decision_msgs::msg::NavResult>::SharedPtr nav_result_sub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    
    rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr relative_goal_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr nav_target_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ask_user_pub_;
    rclcpp::Publisher<ai_decision_msgs::msg::TaskStatus>::SharedPtr task_status_pub_;
    rclcpp::Publisher<ai_decision_msgs::msg::CoverageGrid>::SharedPtr coverage_grid_pub_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr coverage_map_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr frontier_markers_pub_;
    rclcpp::Publisher<ai_decision_msgs::msg::SemanticMap>::SharedPtr semantic_map_pub_;
    
    std::atomic<bool> waiting_for_nav_result_{false};
    bool last_nav_success_{false};
    std::string last_nav_message_;
    std::mutex nav_result_mutex_;
    std::condition_variable nav_result_cv_;
    
    std::atomic<bool> vision_healthy_{false};
    std::atomic<int> vision_fail_count_{0};
    std::atomic<bool> system_healthy_{false};
    std::atomic<bool> first_instruction_checked_{false};
    rclcpp::Time last_image_time_{0, 0, RCL_ROS_TIME};
    rclcpp::Time last_nav_result_time_{0, 0, RCL_ROS_TIME};
    static constexpr int MAX_VISION_FAILS = 3;
    static constexpr double HEALTH_TIMEOUT_SEC = 5.0;
    
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    
    double robot_x_{0.0};
    double robot_y_{0.0};
    double robot_yaw_{0.0};
    std::mutex pose_mutex_;
    
    std::shared_ptr<ai_decision::LLMService> llm_service_;
    std::shared_ptr<ai_decision::VisionProcessor> vision_processor_;
    std::unique_ptr<SemanticMemory> memory_;
    std::unique_ptr<CoverageLayer> coverage_layer_;
    
    std::vector<VisualFrontier> current_frontiers_;
    int selected_frontier_id_{-1};
    
    std::thread decision_thread_;
    std::queue<std::string> instruction_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::atomic<bool> running_{true};
    
    std::mutex image_mutex_;
    cv::Mat latest_image_;
    cv::Mat latest_depth_;
    bool has_image_{false};
    bool has_depth_{false};
    
    // Async vision processing
    std::future<ScanResult> vision_future_;
    bool vision_processing_{false};
    std::mutex vision_mutex_;
    
    std::string last_user_response_;
    std::mutex user_response_mutex_;
    std::condition_variable user_response_cv_;
    bool waiting_for_user_response_{false};
    
    std::atomic<bool> is_paused_{false};
    std::mutex pause_mutex_;
    std::condition_variable pause_cv_;
    
    std::atomic<bool> is_cancelled_{false};
    std::string current_target_;
    std::string last_found_object_id_;
    int detect_count_{0};
};

} // namespace ai_decision_ros

#endif // AI_DECISION_ROS_DECISION_NODE_HPP

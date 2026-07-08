#ifndef AI_DECISION_COVERAGE_LAYER_HPP
#define AI_DECISION_COVERAGE_LAYER_HPP

#include <vector>
#include <mutex>
#include <cmath>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <nlohmann/json.hpp>

namespace ai_decision {

struct CameraFrustum {
    double origin_x{0.0};
    double origin_y{0.0};
    double origin_z{0.0};
    double yaw{0.0};
    double pitch{0.0};
    
    double horizontal_fov{1.047};
    double vertical_fov{0.785};
    double near_plane{0.1};
    double far_plane{5.0};
    
    double max_height{2.0};
    double min_height{0.0};
};

class CoverageLayer {
public:
    struct Config {
        double resolution{0.1};
        double width{20.0};
        double height{20.0};
        double origin_x{-10.0};
        double origin_y{-10.0};
        double confidence_threshold{50.0};
        double decay_rate{0.05};
        int cleanup_interval{100};
    };
    
    CoverageLayer() : config_{} {
        initialize_grid();
    }
    
    explicit CoverageLayer(const Config& config) : config_(config) {
        initialize_grid();
    }
    
    void update_from_frustum(const CameraFrustum& frustum) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        int center_i = world_to_grid_x(frustum.origin_x);
        int center_j = world_to_grid_y(frustum.origin_y);
        
        double half_h_fov = frustum.horizontal_fov / 2.0;
        double max_range_cells = frustum.far_plane / config_.resolution;
        
        for (int di = -static_cast<int>(max_range_cells); di <= static_cast<int>(max_range_cells); ++di) {
            for (int dj = -static_cast<int>(max_range_cells); dj <= static_cast<int>(max_range_cells); ++dj) {
                int i = center_i + di;
                int j = center_j + dj;
                
                if (!is_valid_cell(i, j)) continue;
                
                double world_x = grid_to_world_x(i);
                double world_y = grid_to_world_y(j);
                
                if (is_in_frustum(world_x, world_y, frustum)) {
                    coverage_grid_[i][j] = std::min(100, coverage_grid_[i][j] + 20);
                }
            }
        }
        
        update_count_++;
        if (update_count_ % config_.cleanup_interval == 0) {
            apply_global_decay();
        }
    }
    
    double get_coverage_percentage() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        int covered_cells = 0;
        int total_cells = 0;
        
        for (int i = 0; i < grid_width_; ++i) {
            for (int j = 0; j < grid_height_; ++j) {
                if (coverage_grid_[i][j] >= 0) {
                    total_cells++;
                    if (coverage_grid_[i][j] >= config_.confidence_threshold) {
                        covered_cells++;
                    }
                }
            }
        }
        
        return total_cells > 0 ? (100.0 * covered_cells / total_cells) : 0.0;
    }
    
    bool is_covered(double world_x, double world_y) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        int i = world_to_grid_x(world_x);
        int j = world_to_grid_y(world_y);
        
        if (!is_valid_cell(i, j)) return false;
        
        return coverage_grid_[i][j] >= config_.confidence_threshold;
    }
    
    std::vector<std::pair<double, double>> find_uncovered_frontiers(
        const nav_msgs::msg::OccupancyGrid& slam_map) const {
        
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::pair<double, double>> frontiers;
        
        double slam_resolution = slam_map.info.resolution;
        int slam_width = slam_map.info.width;
        int slam_height = slam_map.info.height;
        
        for (int i = 1; i < slam_width - 1; ++i) {
            for (int j = 1; j < slam_height - 1; ++j) {
                int idx = j * slam_width + i;
                int8_t cell_value = slam_map.data[idx];
                
                if (cell_value == 0) {
                    double world_x = slam_map.info.origin.position.x + i * slam_resolution;
                    double world_y = slam_map.info.origin.position.y + j * slam_resolution;
                    
                    if (!is_covered(world_x, world_y)) {
                        frontiers.emplace_back(world_x, world_y);
                    }
                }
            }
        }
        
        return frontiers;
    }
    
    nav_msgs::msg::OccupancyGrid to_ros_message() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        nav_msgs::msg::OccupancyGrid msg;
        msg.header.frame_id = "map";
        msg.info.resolution = config_.resolution;
        msg.info.width = grid_width_;
        msg.info.height = grid_height_;
        msg.info.origin.position.x = config_.origin_x;
        msg.info.origin.position.y = config_.origin_y;
        msg.info.origin.position.z = 0.0;
        msg.info.origin.orientation.w = 1.0;
        
        msg.data.resize(grid_width_ * grid_height_);
        
        for (int i = 0; i < grid_width_; ++i) {
            for (int j = 0; j < grid_height_; ++j) {
                int idx = j * grid_width_ + i;
                msg.data[idx] = coverage_grid_[i][j];
            }
        }
        
        return msg;
    }
    
    nlohmann::json get_statistics() const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        int covered_cells = 0;
        int unknown_cells = 0;
        int total_cells = grid_width_ * grid_height_;
        
        for (int i = 0; i < grid_width_; ++i) {
            for (int j = 0; j < grid_height_; ++j) {
                if (coverage_grid_[i][j] < 0) {
                    unknown_cells++;
                } else if (coverage_grid_[i][j] >= config_.confidence_threshold) {
                    covered_cells++;
                }
            }
        }
        
        nlohmann::json stats;
        stats["total_cells"] = total_cells;
        stats["covered_cells"] = covered_cells;
        stats["unknown_cells"] = unknown_cells;
        stats["coverage_percentage"] = get_coverage_percentage();
        stats["resolution"] = config_.resolution;
        
        return stats;
    }
    
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        initialize_grid();
    }
    
    void set_resolution(double resolution) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_.resolution = resolution;
        initialize_grid();
    }

private:
    Config config_;
    std::vector<std::vector<int8_t>> coverage_grid_;
    int grid_width_{0};
    int grid_height_{0};
    mutable std::mutex mutex_;
    int update_count_{0};
    
    void initialize_grid() {
        grid_width_ = static_cast<int>(config_.width / config_.resolution);
        grid_height_ = static_cast<int>(config_.height / config_.resolution);
        
        coverage_grid_.clear();
        coverage_grid_.resize(grid_width_, std::vector<int8_t>(grid_height_, -1));
    }
    
    int world_to_grid_x(double world_x) const {
        return static_cast<int>((world_x - config_.origin_x) / config_.resolution);
    }
    
    int world_to_grid_y(double world_y) const {
        return static_cast<int>((world_y - config_.origin_y) / config_.resolution);
    }
    
    double grid_to_world_x(int i) const {
        return config_.origin_x + (i + 0.5) * config_.resolution;
    }
    
    double grid_to_world_y(int j) const {
        return config_.origin_y + (j + 0.5) * config_.resolution;
    }
    
    bool is_valid_cell(int i, int j) const {
        return i >= 0 && i < grid_width_ && j >= 0 && j < grid_height_;
    }
    
    bool is_in_frustum(double world_x, double world_y, const CameraFrustum& frustum) const {
        double dx = world_x - frustum.origin_x;
        double dy = world_y - frustum.origin_y;
        
        double distance = std::sqrt(dx*dx + dy*dy);
        
        if (distance < frustum.near_plane || distance > frustum.far_plane) {
            return false;
        }
        
        double angle_to_point = std::atan2(dy, dx);
        double relative_angle = angle_to_point - frustum.yaw;
        
        while (relative_angle > M_PI) relative_angle -= 2.0 * M_PI;
        while (relative_angle < -M_PI) relative_angle += 2.0 * M_PI;
        
        double half_h_fov = frustum.horizontal_fov / 2.0;
        
        return std::abs(relative_angle) <= half_h_fov;
    }
    
    void apply_global_decay() {
        for (int i = 0; i < grid_width_; ++i) {
            for (int j = 0; j < grid_height_; ++j) {
                if (coverage_grid_[i][j] > 0) {
                    coverage_grid_[i][j] = std::max(0, 
                        coverage_grid_[i][j] - static_cast<int8_t>(config_.decay_rate * 100));
                }
            }
        }
    }
};

} // namespace ai_decision

#endif // AI_DECISION_COVERAGE_LAYER_HPP

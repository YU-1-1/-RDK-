#ifndef AI_DECISION_CONFIG_HPP
#define AI_DECISION_CONFIG_HPP

#include <string>
#include <memory>
#include <mutex>
#include <fstream>
#include <sstream>
#include <cstdlib>

namespace ai_decision {

class Config {
public:
    std::string api_key;
    std::string backend{"qwen"};
    std::string base_url;
    std::string model_name{"qwen-plus"};
    int timeout_ms{30000};
    int max_retries{3};
    std::string prompts_dir{"prompts"};
    
    static std::shared_ptr<Config> instance() {
        static std::shared_ptr<Config> inst = std::shared_ptr<Config>(new Config());
        return inst;
    }
    
    bool load_from_file(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) {
            return false;
        }
        
        std::string line;
        while (std::getline(file, line)) {
            size_t pos = line.find('=');
            if (pos == std::string::npos) continue;
            
            std::string key = line.substr(0, pos);
            std::string value = line.substr(pos + 1);
            
            if (key == "api_key") api_key = value;
            else if (key == "backend") backend = value;
            else if (key == "base_url") base_url = value;
            else if (key == "model_name") model_name = value;
            else if (key == "timeout_ms") timeout_ms = std::stoi(value);
            else if (key == "max_retries") max_retries = std::stoi(value);
            else if (key == "prompts_dir") prompts_dir = value;
        }
        return true;
    }
    
    void load_from_env() {
        const char* env_api_key = std::getenv("AI_DECISION_API_KEY");
        if (env_api_key) api_key = env_api_key;
        
        const char* env_backend = std::getenv("AI_DECISION_BACKEND");
        if (env_backend) backend = env_backend;
        
        const char* env_base_url = std::getenv("AI_DECISION_BASE_URL");
        if (env_base_url) base_url = env_base_url;
        
        const char* env_model = std::getenv("AI_DECISION_MODEL");
        if (env_model) model_name = env_model;
    }
    
    std::string get_prompt_path(const std::string& filename) const {
        return prompts_dir + "/" + filename;
    }

private:
    Config() = default;
};

} // namespace ai_decision

#endif // AI_DECISION_CONFIG_HPP

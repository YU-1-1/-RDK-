#ifndef AI_DECISION_PROMPT_MANAGER_HPP
#define AI_DECISION_PROMPT_MANAGER_HPP

#include <string>
#include <memory>
#include <fstream>
#include <sstream>
#include <ai_decision/types.hpp>

namespace ai_decision {

class PromptManager {
public:
    static std::shared_ptr<PromptManager> instance() {
        static std::shared_ptr<PromptManager> inst = std::shared_ptr<PromptManager>(new PromptManager());
        return inst;
    }
    
    bool load_prompts(const std::string& prompts_dir) {
        prompts_dir_ = prompts_dir;
        control_prompt_ = load_file(prompts_dir + "/control_prompt.txt");
        scan_prompt_ = load_file(prompts_dir + "/scan_prompt.txt");
        return !control_prompt_.empty();
    }
    
    std::string build_scan_prompt() const {
        return scan_prompt_;
    }
    
    const std::string& get_control_prompt() const { return control_prompt_; }
    const std::string& get_scan_prompt() const { return scan_prompt_; }

private:
    PromptManager() = default;
    
    std::string prompts_dir_;
    std::string control_prompt_;
    std::string scan_prompt_;
    
    std::string load_file(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) {
            return "";
        }
        std::stringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }
};

} // namespace ai_decision

#endif // AI_DECISION_PROMPT_MANAGER_HPP

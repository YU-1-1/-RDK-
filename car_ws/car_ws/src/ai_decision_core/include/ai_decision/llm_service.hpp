#ifndef AI_DECISION_LLM_SERVICE_HPP
#define AI_DECISION_LLM_SERVICE_HPP

#include <string>
#include <memory>
#include <ai_decision/types.hpp>
#include <ai_decision/config.hpp>
#include <ai_decision/model_backend.hpp>
#include <ai_decision/prompt_manager.hpp>
#include <ai_decision/json_parser.hpp>

namespace ai_decision {

class LLMService {
public:
    LLMService() 
        : config_(Config::instance()), 
          prompt_manager_(PromptManager::instance()) {
        backends_["openai"] = std::make_unique<OpenAIBackend>();
        backends_["qwen"] = std::make_unique<QwenBackend>();
        current_backend_ = config_->backend;
    }
    
    Action decide(const DecisionContext& context) {
        std::string prompt = build_prompt(context);
        
        ModelBackend* backend = backends_[current_backend_].get();
        if (!backend) {
            throw std::runtime_error("Backend not found: " + current_backend_);
        }
        
        std::string response = backend->generate(prompt, config_->api_key);
        std::string json_str = JsonParser::extract_json_from_response(response);
        
        return JsonParser::parse_action(json_str);
    }
    
    ScanResult analyze_image(const std::string& image_base64) {
        std::string prompt = prompt_manager_->get_scan_prompt();
        
        ModelBackend* backend = backends_[current_backend_].get();
        if (!backend) {
            throw std::runtime_error("Backend not found: " + current_backend_);
        }
        
        std::string response = backend->generate_with_image(prompt, image_base64, config_->api_key);
        return JsonParser::parse_scan_result(response);
    }

private:
    std::shared_ptr<Config> config_;
    std::shared_ptr<PromptManager> prompt_manager_;
    std::map<std::string, std::unique_ptr<ModelBackend>> backends_;
    std::string current_backend_;
    
    std::string build_prompt(const DecisionContext& context) {
        std::string prompt = prompt_manager_->get_control_prompt();
        
        replace_all(prompt, "{USER_TASK}", context.user_goal);
        replace_all(prompt, "{PREVIOUS_ACTIONS}", format_history(context.history));
        replace_all(prompt, "{MEMORY}", context.user_feedback);
        
        return prompt;
    }
    
    void replace_all(std::string& str, const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = str.find(from, pos)) != std::string::npos) {
            str.replace(pos, from.length(), to);
            pos += to.length();
        }
    }
    
    std::string format_history(const std::vector<HistoryEntry>& history) {
        if (history.empty()) {
            return "No previous actions.";
        }
        
        std::string result;
        for (size_t i = 0; i < history.size(); ++i) {
            const auto& entry = history[i];
            result += std::to_string(i + 1) + ". " + 
                      Action::action_type_to_string(entry.action.type) + "\n";
            result += "   Result: " + entry.result.function_return + "\n\n";
        }
        return result;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_LLM_SERVICE_HPP

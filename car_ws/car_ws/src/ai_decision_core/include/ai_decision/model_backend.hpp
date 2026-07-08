#ifndef AI_DECISION_MODEL_BACKEND_HPP
#define AI_DECISION_MODEL_BACKEND_HPP

#include <string>
#include <memory>
#include <ai_decision/types.hpp>
#include <ai_decision/http_client.hpp>
#include <ai_decision/json_parser.hpp>
#include <nlohmann/json.hpp>

namespace ai_decision {

class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    
    virtual std::string generate(const std::string& prompt, const std::string& api_key) = 0;
    virtual std::string generate_with_image(const std::string& prompt, 
                                            const std::string& image_base64,
                                            const std::string& api_key) = 0;
    
    virtual std::string get_name() const = 0;
};

class OpenAIBackend : public ModelBackend {
public:
    OpenAIBackend() : base_url_("https://api.openai.com/v1/chat/completions") {}
    
    std::string generate(const std::string& prompt, const std::string& api_key) override {
        nlohmann::json body;
        body["model"] = "gpt-4o";
        body["messages"] = nlohmann::json::array({
            {{"role", "system"}, {"content", prompt}}
        });
        body["temperature"] = 0.7;
        
        std::map<std::string, std::string> headers = {
            {"Content-Type", "application/json"},
            {"Authorization", "Bearer " + api_key}
        };
        
        HttpResponse response = client_.post(base_url_, body.dump(), headers);
        if (!response.success) {
            throw std::runtime_error("OpenAI API error: " + response.error);
        }
        
        auto j = nlohmann::json::parse(response.body);
        return j["choices"][0]["message"]["content"].get<std::string>();
    }
    
    std::string generate_with_image(const std::string& prompt,
                                    const std::string& image_base64,
                                    const std::string& api_key) override {
        nlohmann::json body;
        body["model"] = "gpt-4o";
        body["messages"] = nlohmann::json::array({
            {{"role", "user"}, {"content", nlohmann::json::array({
                {{"type", "text"}, {"text", prompt}},
                {{"type", "image_url"}, {"image_url", {{"url", "data:image/jpeg;base64," + image_base64}}}}
            })}}
        });
        body["max_tokens"] = 1000;
        
        std::map<std::string, std::string> headers = {
            {"Content-Type", "application/json"},
            {"Authorization", "Bearer " + api_key}
        };
        
        HttpResponse response = client_.post(base_url_, body.dump(), headers);
        if (!response.success) {
            throw std::runtime_error("OpenAI Vision API error: " + response.error);
        }
        
        auto j = nlohmann::json::parse(response.body);
        return j["choices"][0]["message"]["content"].get<std::string>();
    }
    
    std::string get_name() const override { return "openai"; }

private:
    HttpClient client_;
    std::string base_url_;
};

class QwenBackend : public ModelBackend {
public:
    QwenBackend() : base_url_("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions") {}
    
    std::string generate(const std::string& prompt, const std::string& api_key) override {
        nlohmann::json body;
        body["model"] = "qwen-plus";
        body["messages"] = nlohmann::json::array({
            {{"role", "system"}, {"content", prompt}}
        });
        body["temperature"] = 0.7;
        
        std::map<std::string, std::string> headers = {
            {"Content-Type", "application/json"},
            {"Authorization", "Bearer " + api_key}
        };
        
        HttpResponse response = client_.post(base_url_, body.dump(), headers);
        if (!response.success) {
            throw std::runtime_error("Qwen API error: " + response.error);
        }
        
        auto j = nlohmann::json::parse(response.body);
        return j["choices"][0]["message"]["content"].get<std::string>();
    }
    
    std::string generate_with_image(const std::string& prompt,
                                    const std::string& image_base64,
                                    const std::string& api_key) override {
        std::cout << "[DEBUG] QwenBackend::generate_with_image() called" << std::endl;
        std::cout << "[DEBUG] Prompt length: " << prompt.length() << std::endl;
        std::cout << "[DEBUG] Image base64 length: " << image_base64.length() << std::endl;
        std::cout << "[DEBUG] API Key configured: " << (!api_key.empty() ? "YES" : "NO") << std::endl;
        
        nlohmann::json body;
        body["model"] = "qwen-vl-plus";
        body["messages"] = nlohmann::json::array({
            {{"role", "user"}, {"content", nlohmann::json::array({
                {{"type", "image_url"}, {"image_url", {{"url", "data:image/jpeg;base64," + image_base64}}}},
                {{"type", "text"}, {"text", prompt}}
            })}}
        });
        
        std::cout << "[DEBUG] Request body prepared" << std::endl;
        
        std::map<std::string, std::string> headers = {
            {"Content-Type", "application/json"},
            {"Authorization", "Bearer " + api_key}
        };
        
        std::cout << "[DEBUG] Sending HTTP request..." << std::endl;
        HttpResponse response = client_.post(base_url_, body.dump(), headers);
        std::cout << "[DEBUG] HTTP Response received, status: " << response.status_code << std::endl;
        std::cout << "[DEBUG] HTTP Response body length: " << response.body.length() << std::endl;
        
        if (!response.success) {
            std::cout << "[DEBUG] HTTP Request failed: " << response.error << std::endl;
            throw std::runtime_error("Qwen VL API error: " + response.error + " (status: " + std::to_string(response.status_code) + ")");
        }
        
        auto j = nlohmann::json::parse(response.body);
        std::string result = j["choices"][0]["message"]["content"].get<std::string>();
        std::cout << "[DEBUG] Parsed result from JSON" << std::endl;
        
        return result;
    }
    
    std::string get_name() const override { return "qwen"; }

private:
    HttpClient client_;
    std::string base_url_;
};

} // namespace ai_decision

#endif // AI_DECISION_MODEL_BACKEND_HPP

#ifndef AI_DECISION_HTTP_CLIENT_HPP
#define AI_DECISION_HTTP_CLIENT_HPP

#include <string>
#include <functional>
#include <memory>
#include <map>
#include <curl/curl.h>

namespace ai_decision {

struct HttpResponse {
    long status_code{0};
    std::string body;
    std::string error;
    bool success{false};
};

class HttpClient {
public:
    HttpClient();
    ~HttpClient();
    
    HttpResponse post(const std::string& url,
                      const std::string& body,
                      const std::map<std::string, std::string>& headers = {},
                      int timeout_ms = 30000);
    
    void post_streaming(const std::string& url,
                        const std::string& body,
                        const std::map<std::string, std::string>& headers,
                        std::function<bool(const std::string&)> on_chunk,
                        int timeout_ms = 30000);
    
    void set_timeout(int timeout_ms) { default_timeout_ms_ = timeout_ms; }
    void set_max_retries(int retries) { max_retries_ = retries; }

private:
    static size_t write_callback(void* contents, size_t size, size_t nmemb, void* userp);
    static size_t write_stream_callback(void* contents, size_t size, size_t nmemb, void* userp);
    
    int default_timeout_ms_{30000};
    int max_retries_{3};
};

} // namespace ai_decision

#endif // AI_DECISION_HTTP_CLIENT_HPP

#include <ai_decision/http_client.hpp>
#include <cstring>

namespace ai_decision {

namespace {
struct WriteData {
    std::string* body;
};

struct StreamData {
    std::function<bool(const std::string&)>* callback;
    std::string buffer;
};
}

HttpClient::HttpClient() {
    curl_global_init(CURL_GLOBAL_DEFAULT);
}

HttpClient::~HttpClient() {
    curl_global_cleanup();
}

size_t HttpClient::write_callback(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t total_size = size * nmemb;
    WriteData* data = static_cast<WriteData*>(userp);
    data->body->append(static_cast<char*>(contents), total_size);
    return total_size;
}

size_t HttpClient::write_stream_callback(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t total_size = size * nmemb;
    StreamData* data = static_cast<StreamData*>(userp);
    
    data->buffer.append(static_cast<char*>(contents), total_size);
    
    size_t pos = 0;
    while (pos < data->buffer.size()) {
        if (data->buffer.compare(pos, 6, "data: ") == 0) {
            size_t end = data->buffer.find('\n', pos);
            if (end != std::string::npos) {
                std::string chunk = data->buffer.substr(pos + 6, end - pos - 6);
                if (chunk != "[DONE]") {
                    if (!(*data->callback)(chunk)) {
                        return 0;
                    }
                }
                pos = end + 1;
            } else {
                break;
            }
        } else {
            size_t next = data->buffer.find('\n', pos);
            if (next != std::string::npos) {
                pos = next + 1;
            } else {
                break;
            }
        }
    }
    
    data->buffer = data->buffer.substr(pos);
    return total_size;
}

HttpResponse HttpClient::post(const std::string& url,
                              const std::string& body,
                              const std::map<std::string, std::string>& headers,
                              int timeout_ms) {
    HttpResponse response;
    
    for (int retry = 0; retry < max_retries_; ++retry) {
        CURL* curl = curl_easy_init();
        if (!curl) {
            response.error = "Failed to initialize curl";
            continue;
        }
        
        struct curl_slist* chunk = nullptr;
        for (const auto& h : headers) {
            std::string header = h.first + ": " + h.second;
            chunk = curl_slist_append(chunk, header.c_str());
        }
        
        std::string response_body;
        WriteData write_data{&response_body};
        
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, chunk);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &write_data);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeout_ms > 0 ? timeout_ms : default_timeout_ms_);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
        
        CURLcode res = curl_easy_perform(curl);
        
        if (res == CURLE_OK) {
            curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &response.status_code);
            response.body = response_body;
            response.success = (response.status_code >= 200 && response.status_code < 300);
            curl_slist_free_all(chunk);
            curl_easy_cleanup(curl);
            break;
        } else {
            response.error = curl_easy_strerror(res);
            curl_slist_free_all(chunk);
            curl_easy_cleanup(curl);
        }
    }
    
    return response;
}

void HttpClient::post_streaming(const std::string& url,
                                const std::string& body,
                                const std::map<std::string, std::string>& headers,
                                std::function<bool(const std::string&)> on_chunk,
                                int timeout_ms) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        return;
    }
    
    struct curl_slist* chunk = nullptr;
    for (const auto& h : headers) {
        std::string header = h.first + ": " + h.second;
        chunk = curl_slist_append(chunk, header.c_str());
    }
    
    StreamData stream_data;
    stream_data.callback = &on_chunk;
    
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, chunk);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_stream_callback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &stream_data);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeout_ms > 0 ? timeout_ms : default_timeout_ms_);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
    
    curl_easy_perform(curl);
    
    curl_slist_free_all(chunk);
    curl_easy_cleanup(curl);
}

} // namespace ai_decision

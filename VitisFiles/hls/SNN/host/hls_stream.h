#pragma once
#include <queue>
#include <stdexcept>
namespace hls {
template <class T> class stream {
    std::queue<T> q;
public:
    bool empty() const { return q.empty(); }
    void write(const T& v) { q.push(v); }
    T read() { if (empty()) throw std::runtime_error("empty stream"); T v=q.front(); q.pop(); return v; }
};
}

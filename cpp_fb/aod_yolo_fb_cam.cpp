#include <dnndk/n2cube.h>

#include <linux/fb.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* AOD_KERNEL_NAME = "aodnet_240x320";
const char* AOD_INPUT_NODE = "conv1_conv";
const char* AOD_OUTPUT_NODE = "conv5_conv";

const char* YOLO_KERNEL_NAME = "tf_yolov3_tiny_1class";
const char* YOLO_INPUT_NODE = "conv2d_1_convolution";
const char* YOLO_OUTPUT_NODE1 = "conv2d_10_convolution";
const char* YOLO_OUTPUT_NODE2 = "conv2d_13_convolution";

const int CAPTURE_W = 640;
const int CAPTURE_H = 480;
const int AOD_W = 320;
const int AOD_H = 240;
const int YOLO_W = 416;
const int YOLO_H = 416;
const int YOLO_RESIZED_W = 416;
const int YOLO_RESIZED_H = 312;
const int YOLO_PAD_Y = 52;
const int YOLO_PAD_X = 0;
const int PROFILE_WINDOW = 100;

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) {
    g_stop = 1;
}

void load_model_library(const char* path) {
    void* handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        std::fprintf(stderr, "failed to dlopen %s: %s\n", path, dlerror());
        std::exit(1);
    }
    std::printf("Loaded model library: %s\n", path);
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(
               clock::now().time_since_epoch())
        .count();
}

float clamp_input_u8(unsigned char v) {
    const float maxv = 127.0f / 128.0f;
    float f = static_cast<float>(v) * (1.0f / 255.0f);
    return f > maxv ? maxv : f;
}

unsigned char f32_to_u8_trunc(float v) {
    v *= 255.0f;
    if (v < 0.0f) return 0;
    if (v > 255.0f) return 255;
    return static_cast<unsigned char>(v);
}

void bgr_u8_to_rgb_f32_clamp(const cv::Mat& src_bgr, float* dst_rgb) {
    const int pixels = src_bgr.rows * src_bgr.cols;
    const unsigned char* src = src_bgr.ptr<unsigned char>(0);
    for (int p = 0; p < pixels; ++p) {
        const unsigned char* s = src + p * 3;
        float* d = dst_rgb + p * 3;
        d[0] = clamp_input_u8(s[2]);
        d[1] = clamp_input_u8(s[1]);
        d[2] = clamp_input_u8(s[0]);
    }
}

void aod_post_rgb_f32_to_bgr_u8(const float* k_rgb, const float* i_rgb,
                                cv::Mat* dst_bgr) {
    const int pixels = dst_bgr->rows * dst_bgr->cols;
    unsigned char* dst = dst_bgr->ptr<unsigned char>(0);
    for (int p = 0; p < pixels; ++p) {
        const float* k = k_rgb + p * 3;
        const float* i = i_rgb + p * 3;
        unsigned char r = f32_to_u8_trunc(k[0] * i[0] - k[0] + 1.0f);
        unsigned char g = f32_to_u8_trunc(k[1] * i[1] - k[1] + 1.0f);
        unsigned char b = f32_to_u8_trunc(k[2] * i[2] - k[2] + 1.0f);
        unsigned char* d = dst + p * 3;
        d[0] = b;
        d[1] = g;
        d[2] = r;
    }
}

void yolo_resized_bgr_to_letterbox_rgb_f32(const cv::Mat& src_bgr,
                                           float* dst_rgb) {
    const float pad = 128.0f / 255.0f;
    std::fill(dst_rgb, dst_rgb + YOLO_H * YOLO_W * 3, pad);
    for (int y = 0; y < src_bgr.rows; ++y) {
        const unsigned char* src_row = src_bgr.ptr<unsigned char>(y);
        float* dst_row = dst_rgb + ((y + YOLO_PAD_Y) * YOLO_W + YOLO_PAD_X) * 3;
        for (int x = 0; x < src_bgr.cols; ++x) {
            const unsigned char* s = src_row + x * 3;
            float* d = dst_row + x * 3;
            d[0] = clamp_input_u8(s[2]);
            d[1] = clamp_input_u8(s[1]);
            d[2] = clamp_input_u8(s[0]);
        }
    }
}

struct Candidate {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
};

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float box_iou(const Candidate& a, const Candidate& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w = std::max(0.0f, xx2 - xx1 + 1.0f);
    float h = std::max(0.0f, yy2 - yy1 + 1.0f);
    float inter = w * h;
    float area_a = (a.x2 - a.x1 + 1.0f) * (a.y2 - a.y1 + 1.0f);
    float area_b = (b.x2 - b.x1 + 1.0f) * (b.y2 - b.y1 + 1.0f);
    return inter / (area_a + area_b - inter);
}

void decode_head_1class(const float* feats, int h, int w, const float* anchors,
                        const float* input_shape, const float* image_shape,
                        float score_thresh, std::vector<Candidate>* candidates) {
    const int na = 3;
    const int per_anchor = 6;
    const float inv_gw = 1.0f / static_cast<float>(w);
    const float inv_gh = 1.0f / static_cast<float>(h);
    const float inv_iw = 1.0f / input_shape[1];
    const float inv_ih = 1.0f / input_shape[0];

    float scale_min = std::min(input_shape[0] / image_shape[0],
                               input_shape[1] / image_shape[1]);
    float new_h = image_shape[0] * scale_min;
    float new_w = image_shape[1] * scale_min;
    float offset_y = (input_shape[0] - new_h) * 0.5f / input_shape[0];
    float offset_x = (input_shape[1] - new_w) * 0.5f / input_shape[1];
    float scale_y = input_shape[0] / new_h;
    float scale_x = input_shape[1] / new_w;

    const int total = h * w * na;
    for (int idx = 0; idx < total; ++idx) {
        int cell_idx = idx / na;
        int a_idx = idx % na;
        int gy = cell_idx / w;
        int gx = cell_idx % w;
        const float* pred = feats + (cell_idx * na + a_idx) * per_anchor;

        float score = sigmoid(pred[4]) * sigmoid(pred[5]);
        if (score < score_thresh) continue;

        float bx = (sigmoid(pred[0]) + static_cast<float>(gx)) * inv_gw;
        float by = (sigmoid(pred[1]) + static_cast<float>(gy)) * inv_gh;
        float bw = std::exp(pred[2]) * anchors[a_idx * 2] * inv_iw;
        float bh = std::exp(pred[3]) * anchors[a_idx * 2 + 1] * inv_ih;

        by = (by - offset_y) * scale_y;
        bh *= scale_y;
        bx = (bx - offset_x) * scale_x;
        bw *= scale_x;

        Candidate c;
        c.y1 = (by - bh * 0.5f) * image_shape[0];
        c.y2 = (by + bh * 0.5f) * image_shape[0];
        c.x1 = (bx - bw * 0.5f) * image_shape[1];
        c.x2 = (bx + bw * 0.5f) * image_shape[1];
        c.score = score;
        candidates->push_back(c);
    }
}

int yolo_postprocess_1class(const float* feat1, int h1, int w1,
                            const float* anchors1,
                            const float* feat2, int h2, int w2,
                            const float* anchors2,
                            const float* input_shape,
                            const float* image_shape,
                            float score_thresh,
                            float nms_thresh,
                            int max_candidates,
                            Candidate* out,
                            int max_out) {
    std::vector<Candidate> candidates;
    candidates.reserve(256);
    decode_head_1class(feat1, h1, w1, anchors1, input_shape, image_shape,
                       score_thresh, &candidates);
    decode_head_1class(feat2, h2, w2, anchors2, input_shape, image_shape,
                       score_thresh, &candidates);
    if (candidates.empty()) return 0;

    if (max_candidates > 0 &&
        static_cast<int>(candidates.size()) > max_candidates) {
        std::nth_element(candidates.begin(),
                         candidates.begin() + max_candidates,
                         candidates.end(),
                         [](const Candidate& a, const Candidate& b) {
                             return a.score > b.score;
                         });
        candidates.resize(max_candidates);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) {
                  return a.score > b.score;
              });

    std::vector<Candidate> kept;
    kept.reserve(candidates.size());
    int out_count = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const Candidate& c = candidates[i];
        bool keep = true;
        for (size_t j = 0; j < kept.size(); ++j) {
            if (box_iou(c, kept[j]) > nms_thresh) {
                keep = false;
                break;
            }
        }
        if (!keep) continue;
        kept.push_back(c);
        if (out_count < max_out) {
            out[out_count++] = c;
        }
    }
    return out_count;
}

struct StageSample {
    double capture = 0.0;
    double aod_pre = 0.0;
    double aod_dpu = 0.0;
    double aod_post = 0.0;
    double yolo_pre = 0.0;
    double yolo_dpu = 0.0;
    double yolo_post = 0.0;
    double draw = 0.0;
    double display = 0.0;
    double total = 0.0;
};

class ProfileWindow {
public:
    explicit ProfileWindow(size_t window) : window_(window) {}

    void add(const StageSample& s) {
        push(&capture_, s.capture);
        push(&aod_pre_, s.aod_pre);
        push(&aod_dpu_, s.aod_dpu);
        push(&aod_post_, s.aod_post);
        push(&yolo_pre_, s.yolo_pre);
        push(&yolo_dpu_, s.yolo_dpu);
        push(&yolo_post_, s.yolo_post);
        push(&draw_, s.draw);
        push(&display_, s.display);
        push(&total_, s.total);
    }

    void print(int frame_idx) const {
        std::printf("---- profile last %zu frames @ frame %d ----\n",
                    total_.size(), frame_idx);
        print_one("capture", capture_);
        print_one("aod_pre", aod_pre_);
        print_one("aod_dpu", aod_dpu_);
        print_one("aod_post", aod_post_);
        print_one("yolo_pre", yolo_pre_);
        print_one("yolo_dpu", yolo_dpu_);
        print_one("yolo_post", yolo_post_);
        print_one("draw", draw_);
        print_one("display", display_);
        print_one("total", total_);
    }

private:
    void push(std::deque<double>* values, double value) {
        if (values->size() >= window_) values->pop_front();
        values->push_back(value);
    }

    static double percentile(std::deque<double> values, double pct) {
        if (values.empty()) return 0.0;
        std::sort(values.begin(), values.end());
        int idx = static_cast<int>(std::ceil((pct / 100.0) * values.size())) - 1;
        idx = std::max(0, std::min(idx, static_cast<int>(values.size()) - 1));
        return values[idx];
    }

    static void print_one(const char* name, const std::deque<double>& values) {
        if (values.empty()) {
            std::printf("%-12s avg 0.00ms p50 0.00ms p95 0.00ms max 0.00ms\n",
                        name);
            return;
        }
        double sum = std::accumulate(values.begin(), values.end(), 0.0);
        double maxv = *std::max_element(values.begin(), values.end());
        std::printf("%-12s avg %.2fms p50 %.2fms p95 %.2fms max %.2fms\n",
                    name, sum / values.size(), percentile(values, 50.0),
                    percentile(values, 95.0), maxv);
    }

    size_t window_;
    std::deque<double> capture_;
    std::deque<double> aod_pre_;
    std::deque<double> aod_dpu_;
    std::deque<double> aod_post_;
    std::deque<double> yolo_pre_;
    std::deque<double> yolo_dpu_;
    std::deque<double> yolo_post_;
    std::deque<double> draw_;
    std::deque<double> display_;
    std::deque<double> total_;
};

class FramebufferDisplay {
public:
    explicit FramebufferDisplay(const std::string& device, int page)
        : fd_(-1), fb_(nullptr), page_(page) {
        fd_ = open(device.c_str(), O_RDWR);
        if (fd_ < 0) {
            throw std::runtime_error("open framebuffer failed: " + device);
        }
        if (ioctl(fd_, FBIOGET_FSCREENINFO, &finfo_) != 0 ||
            ioctl(fd_, FBIOGET_VSCREENINFO, &vinfo_) != 0) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("FBIOGET_* ioctl failed");
        }
        if (vinfo_.bits_per_pixel != 16 && vinfo_.bits_per_pixel != 24 &&
            vinfo_.bits_per_pixel != 32) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("unsupported framebuffer bpp");
        }
        map_size_ = finfo_.smem_len;
        fb_ = static_cast<unsigned char*>(
            mmap(nullptr, map_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (fb_ == MAP_FAILED) {
            fb_ = nullptr;
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("framebuffer mmap failed");
        }
        std::printf("Framebuffer: %ux%u virtual=%ux%u offset=%u,%u %ubpp line=%u\n",
                    vinfo_.xres, vinfo_.yres, vinfo_.xres_virtual,
                    vinfo_.yres_virtual, vinfo_.xoffset, vinfo_.yoffset,
                    vinfo_.bits_per_pixel, finfo_.line_length);
        std::printf("Framebuffer RGB offsets/lengths: R%u/%u G%u/%u B%u/%u page=%d\n",
                    vinfo_.red.offset, vinfo_.red.length, vinfo_.green.offset,
                    vinfo_.green.length, vinfo_.blue.offset, vinfo_.blue.length,
                    page_);
    }

    ~FramebufferDisplay() {
        if (fb_) munmap(fb_, map_size_);
        if (fd_ >= 0) close(fd_);
    }

    void show(const cv::Mat& bgr) {
        if (page_ == -1) {
            int pages = std::max(1U, vinfo_.yres_virtual / vinfo_.yres);
            for (int page = 0; page < pages; ++page) {
                show_page(bgr, page * static_cast<int>(vinfo_.yres));
            }
            return;
        }
        int base_y = page_ >= 0 ? page_ * static_cast<int>(vinfo_.yres)
                                : static_cast<int>(vinfo_.yoffset);
        show_page(bgr, base_y);
    }

private:
    void show_page(const cv::Mat& bgr, int base_y) {
        const int bytes = vinfo_.bits_per_pixel / 8;
        const int copy_w = std::min<int>(bgr.cols, vinfo_.xres);
        const int copy_h = std::min<int>(bgr.rows, vinfo_.yres);
        const int dst_x0 = vinfo_.xres > static_cast<unsigned int>(bgr.cols)
                               ? (static_cast<int>(vinfo_.xres) - bgr.cols) / 2
                               : 0;
        const int dst_y0 = vinfo_.yres > static_cast<unsigned int>(bgr.rows)
                               ? (static_cast<int>(vinfo_.yres) - bgr.rows) / 2
                               : 0;
        const int src_x0 = bgr.cols > static_cast<int>(vinfo_.xres)
                               ? (bgr.cols - static_cast<int>(vinfo_.xres)) / 2
                               : 0;
        const int src_y0 = bgr.rows > static_cast<int>(vinfo_.yres)
                               ? (bgr.rows - static_cast<int>(vinfo_.yres)) / 2
                               : 0;

        if (base_y < 0 ||
            base_y + static_cast<int>(vinfo_.yres) >
                static_cast<int>(vinfo_.yres_virtual)) {
            base_y = static_cast<int>(vinfo_.yoffset);
        }

        for (int y = 0; y < copy_h; ++y) {
            const unsigned char* src = bgr.ptr<unsigned char>(y + src_y0) + src_x0 * 3;
            unsigned char* dst = fb_ + (base_y + y + dst_y0) * finfo_.line_length +
                                 (dst_x0 + vinfo_.xoffset) * bytes;
            for (int x = 0; x < copy_w; ++x) {
                const unsigned char b = src[x * 3 + 0];
                const unsigned char g = src[x * 3 + 1];
                const unsigned char r = src[x * 3 + 2];
                uint32_t pixel = pack_pixel(r, g, b);
                std::memcpy(dst + x * bytes, &pixel, bytes);
            }
        }
    }

    uint32_t pack_channel(unsigned char value, fb_bitfield field) const {
        if (field.length == 0) return 0;
        uint32_t scaled = value >> (8 - field.length);
        return scaled << field.offset;
    }

    uint32_t pack_pixel(unsigned char r, unsigned char g, unsigned char b) const {
        return pack_channel(r, vinfo_.red) |
               pack_channel(g, vinfo_.green) |
               pack_channel(b, vinfo_.blue);
    }

    int fd_;
    unsigned char* fb_;
    size_t map_size_;
    fb_fix_screeninfo finfo_;
    fb_var_screeninfo vinfo_;
    int page_;
};

class KmsDisplay {
public:
    KmsDisplay(const std::string& device, int requested_w, int requested_h,
               const std::string& scale_mode)
        : fd_(-1), res_(nullptr), conn_(nullptr), old_crtc_(nullptr),
          width_(0), height_(0), crtc_id_(0), connector_id_(0), current_(0),
          pending_(-1),
          requested_w_(requested_w), requested_h_(requested_h),
          scale_mode_(scale_mode) {
        fd_ = open(device.c_str(), O_RDWR | O_CLOEXEC);
        if (fd_ < 0) {
            throw std::runtime_error("open DRM device failed: " + device);
        }

        res_ = drmModeGetResources(fd_);
        if (!res_) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("drmModeGetResources failed");
        }

        find_connector_and_crtc();
        create_dumb_buffer(0);
        create_dumb_buffer(1);
        create_dumb_buffer(2);

        old_crtc_ = drmModeGetCrtc(fd_, crtc_id_);
        uint32_t conn_id = connector_id_;
        if (drmModeSetCrtc(fd_, crtc_id_, buffers_[current_].fb_id, 0, 0,
                           &conn_id, 1, &mode_) != 0) {
            throw std::runtime_error(std::string("drmModeSetCrtc failed: ") +
                                     std::strerror(errno));
        }

        std::printf("DRM/KMS: card=%s connector=%u crtc=%u mode=%ux%u bpp=%u pitch=%u scale=%s\n",
                    device.c_str(), connector_id_, crtc_id_, width_, height_,
                    bpp_, buffers_[0].pitch, scale_mode_.c_str());
    }

    ~KmsDisplay() {
        if (old_crtc_) {
            uint32_t conn_id = connector_id_;
            drmModeSetCrtc(fd_, old_crtc_->crtc_id, old_crtc_->buffer_id,
                           old_crtc_->x, old_crtc_->y, &conn_id, 1,
                           &old_crtc_->mode);
            drmModeFreeCrtc(old_crtc_);
        }
        drain_events();
        for (int i = 0; i < 3; ++i) {
            if (buffers_[i].map) munmap(buffers_[i].map, buffers_[i].size);
            if (buffers_[i].fb_id) drmModeRmFB(fd_, buffers_[i].fb_id);
            if (buffers_[i].handle) {
                drm_mode_destroy_dumb destroy_req;
                std::memset(&destroy_req, 0, sizeof(destroy_req));
                destroy_req.handle = buffers_[i].handle;
                ioctl(fd_, DRM_IOCTL_MODE_DESTROY_DUMB, &destroy_req);
            }
        }
        if (conn_) drmModeFreeConnector(conn_);
        if (res_) drmModeFreeResources(res_);
        if (fd_ >= 0) close(fd_);
    }

    void show(const cv::Mat& bgr) {
        reap_events(false);
        if (pending_ >= 0) {
            return;
        }
        int next = find_free_buffer();
        if (next < 0) {
            return;
        }
        DumbBuffer& buf = buffers_[next];

        if (scale_mode_ == "stretch") {
            cv::resize(bgr, scaled_, cv::Size(width_, height_), 0.0, 0.0,
                       cv::INTER_NEAREST);
            blit_bgr565(scaled_, buf, 0, 0);
        } else if (scale_mode_ == "fit" || scale_mode_ == "fill") {
            float scale_x = static_cast<float>(width_) / static_cast<float>(bgr.cols);
            float scale_y = static_cast<float>(height_) / static_cast<float>(bgr.rows);
            float scale = scale_mode_ == "fill" ? std::max(scale_x, scale_y)
                                                 : std::min(scale_x, scale_y);
            int dst_w = std::max(1, static_cast<int>(bgr.cols * scale + 0.5f));
            int dst_h = std::max(1, static_cast<int>(bgr.rows * scale + 0.5f));
            int dst_x = (width_ - dst_w) / 2;
            int dst_y = (height_ - dst_h) / 2;
            cv::resize(bgr, scaled_, cv::Size(dst_w, dst_h), 0.0, 0.0,
                       cv::INTER_NEAREST);
            blit_bgr565(scaled_, buf, dst_x, dst_y);
        } else {
            const int copy_w = std::min<int>(bgr.cols, width_);
            const int copy_h = std::min<int>(bgr.rows, height_);
            const int dst_x0 = width_ > bgr.cols ? (width_ - bgr.cols) / 2 : 0;
            const int dst_y0 = height_ > bgr.rows ? (height_ - bgr.rows) / 2 : 0;
            const int src_x0 = bgr.cols > width_ ? (bgr.cols - width_) / 2 : 0;
            const int src_y0 = bgr.rows > height_ ? (bgr.rows - height_) / 2 : 0;
            blit_1to1(bgr, buf, dst_x0, dst_y0, copy_w, copy_h, src_x0, src_y0);
        }

        if (drmModePageFlip(fd_, crtc_id_, buf.fb_id,
                            DRM_MODE_PAGE_FLIP_EVENT, this) != 0) {
            throw std::runtime_error(std::string("drmModePageFlip failed: ") +
                                     std::strerror(errno));
        }
        pending_ = next;
    }

private:
    struct DumbBuffer {
        unsigned char* map = nullptr;
        size_t size = 0;
        uint32_t fb_id = 0;
        uint32_t handle = 0;
        uint32_t pitch = 0;
    };

    static void page_flip_handler(int, unsigned int, unsigned int, unsigned int,
                                  void* data) {
        KmsDisplay* self = static_cast<KmsDisplay*>(data);
        self->current_ = self->pending_;
        self->pending_ = -1;
    }

    int find_free_buffer() const {
        for (int i = 0; i < 3; ++i) {
            if (i != current_ && i != pending_) return i;
        }
        return -1;
    }

    void reap_events(bool block) {
        if (pending_ < 0) return;
        pollfd pfd;
        pfd.fd = fd_;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int timeout = block ? -1 : 0;
        int ret = poll(&pfd, 1, timeout);
        if (ret > 0 && (pfd.revents & POLLIN)) {
            drmEventContext ev;
            std::memset(&ev, 0, sizeof(ev));
            ev.version = DRM_EVENT_CONTEXT_VERSION;
            ev.page_flip_handler = page_flip_handler;
            if (drmHandleEvent(fd_, &ev) != 0) {
                throw std::runtime_error(std::string("drmHandleEvent failed: ") +
                                         std::strerror(errno));
            }
        }
    }

    void drain_events() {
        while (pending_ >= 0) {
            reap_events(true);
        }
    }

    void blit_bgr565(const cv::Mat& bgr, DumbBuffer& buf, int dst_x, int dst_y) {
        cv::cvtColor(bgr, bgr565_, cv::COLOR_BGR2BGR565);
        int x0 = std::max(0, dst_x);
        int y0 = std::max(0, dst_y);
        int src_x = x0 - dst_x;
        int src_y = y0 - dst_y;
        int copy_w = std::min(bgr565_.cols - src_x, width_ - x0);
        int copy_h = std::min(bgr565_.rows - src_y, height_ - y0);
        if (copy_w <= 0 || copy_h <= 0) return;

        const int row_bytes = copy_w * 2;
        for (int y = 0; y < copy_h; ++y) {
            const unsigned char* src = bgr565_.ptr<unsigned char>(src_y + y) +
                                       src_x * 2;
            unsigned char* dst = buf.map + (y0 + y) * buf.pitch + x0 * 2;
            std::memcpy(dst, src, row_bytes);
        }
    }

    void prepare_scale_maps(int src_w, int src_h) {
        if (maps_ready_ && map_src_w_ == src_w && map_src_h_ == src_h) return;

        float scale_x = static_cast<float>(width_) / static_cast<float>(src_w);
        float scale_y = static_cast<float>(height_) / static_cast<float>(src_h);
        if (scale_mode_ == "stretch") {
            dst_x_ = 0;
            dst_y_ = 0;
            dst_w_ = width_;
            dst_h_ = height_;
        } else {
            float scale = scale_mode_ == "fill" ? std::max(scale_x, scale_y)
                                                 : std::min(scale_x, scale_y);
            dst_w_ = std::max(1, static_cast<int>(src_w * scale + 0.5f));
            dst_h_ = std::max(1, static_cast<int>(src_h * scale + 0.5f));
            dst_x_ = (width_ - dst_w_) / 2;
            dst_y_ = (height_ - dst_h_) / 2;
        }

        int x0 = std::max(0, dst_x_);
        int y0 = std::max(0, dst_y_);
        int x1 = std::min(width_, dst_x_ + dst_w_);
        int y1 = std::min(height_, dst_y_ + dst_h_);
        draw_x0_ = x0;
        draw_y0_ = y0;
        draw_w_ = std::max(0, x1 - x0);
        draw_h_ = std::max(0, y1 - y0);

        x_map_.assign(draw_w_, 0);
        y_map_.assign(draw_h_, 0);
        for (int x = 0; x < draw_w_; ++x) {
            int sx = ((x + draw_x0_ - dst_x_) * src_w) / dst_w_;
            x_map_[x] = std::max(0, std::min(src_w - 1, sx));
        }
        for (int y = 0; y < draw_h_; ++y) {
            int sy = ((y + draw_y0_ - dst_y_) * src_h) / dst_h_;
            y_map_[y] = std::max(0, std::min(src_h - 1, sy));
        }

        map_src_w_ = src_w;
        map_src_h_ = src_h;
        maps_ready_ = true;
    }

    void blit_scaled_lookup(const cv::Mat& bgr, DumbBuffer& buf) {
        if (draw_w_ <= 0 || draw_h_ <= 0) return;
        for (int y = 0; y < draw_h_; ++y) {
            const unsigned char* src_row = bgr.ptr<unsigned char>(y_map_[y]);
            uint16_t* dst_row = reinterpret_cast<uint16_t*>(
                buf.map + (draw_y0_ + y) * buf.pitch) + draw_x0_;
            for (int x = 0; x < draw_w_; ++x) {
                const unsigned char* src = src_row + x_map_[x] * 3;
                const unsigned char b = src[0];
                const unsigned char g = src[1];
                const unsigned char r = src[2];
                dst_row[x] = static_cast<uint16_t>(((r >> 3) << 11) |
                                                   ((g >> 2) << 5) |
                                                   (b >> 3));
            }
        }
    }

    void blit_1to1(const cv::Mat& bgr, DumbBuffer& buf,
                   int dst_x, int dst_y, int dst_w, int dst_h,
                   int src_x, int src_y) {
        int x0 = std::max(0, dst_x);
        int y0 = std::max(0, dst_y);
        int x1 = std::min(width_, dst_x + dst_w);
        int y1 = std::min(height_, dst_y + dst_h);
        if (x1 <= x0 || y1 <= y0) return;

        for (int y = y0; y < y1; ++y) {
            int sy = src_y + (y - dst_y);
            sy = std::max(0, std::min(bgr.rows - 1, sy));
            const unsigned char* src_row = bgr.ptr<unsigned char>(sy) +
                                           std::max(0, src_x + (x0 - dst_x)) * 3;
            uint16_t* dst_row = reinterpret_cast<uint16_t*>(buf.map + y * buf.pitch);
            for (int x = x0; x < x1; ++x) {
                const unsigned char* src = src_row + (x - x0) * 3;
                const unsigned char b = src[0];
                const unsigned char g = src[1];
                const unsigned char r = src[2];
                dst_row[x] = static_cast<uint16_t>(((r >> 3) << 11) |
                                                   ((g >> 2) << 5) |
                                                   (b >> 3));
            }
        }
    }

    void find_connector_and_crtc() {
        for (int i = 0; i < res_->count_connectors; ++i) {
            drmModeConnector* c = drmModeGetConnector(fd_, res_->connectors[i]);
            if (!c) continue;
            if (c->connection == DRM_MODE_CONNECTED && c->count_modes > 0) {
                conn_ = c;
                break;
            }
            drmModeFreeConnector(c);
        }
        if (!conn_) {
            throw std::runtime_error("no connected DRM connector with modes");
        }

        connector_id_ = conn_->connector_id;
        mode_ = conn_->modes[0];
        bool found_requested = false;
        if (requested_w_ > 0 && requested_h_ > 0) {
            for (int i = 0; i < conn_->count_modes; ++i) {
                if (conn_->modes[i].hdisplay == requested_w_ &&
                    conn_->modes[i].vdisplay == requested_h_) {
                    mode_ = conn_->modes[i];
                    found_requested = true;
                    break;
                }
            }
        }
        for (int i = 0; i < conn_->count_modes; ++i) {
            if (!found_requested && (conn_->modes[i].type & DRM_MODE_TYPE_PREFERRED)) {
                mode_ = conn_->modes[i];
                break;
            }
        }
        if (requested_w_ > 0 && requested_h_ > 0 && !found_requested) {
            std::printf("DRM/KMS: requested mode %dx%d is not advertised; using %ux%u\n",
                        requested_w_, requested_h_, mode_.hdisplay, mode_.vdisplay);
        }
        width_ = mode_.hdisplay;
        height_ = mode_.vdisplay;

        drmModeEncoder* enc = nullptr;
        if (conn_->encoder_id) {
            enc = drmModeGetEncoder(fd_, conn_->encoder_id);
        }
        if (enc && enc->crtc_id) {
            crtc_id_ = enc->crtc_id;
            drmModeFreeEncoder(enc);
            return;
        }

        for (int e = 0; e < conn_->count_encoders; ++e) {
            enc = drmModeGetEncoder(fd_, conn_->encoders[e]);
            if (!enc) continue;
            for (int c = 0; c < res_->count_crtcs; ++c) {
                if (enc->possible_crtcs & (1 << c)) {
                    crtc_id_ = res_->crtcs[c];
                    drmModeFreeEncoder(enc);
                    return;
                }
            }
            drmModeFreeEncoder(enc);
        }
        throw std::runtime_error("no usable CRTC for DRM connector");
    }

    void create_dumb_buffer(int idx) {
        DumbBuffer& buf = buffers_[idx];
        drm_mode_create_dumb create_req;
        std::memset(&create_req, 0, sizeof(create_req));
        create_req.width = width_;
        create_req.height = height_;
        create_req.bpp = bpp_;
        if (ioctl(fd_, DRM_IOCTL_MODE_CREATE_DUMB, &create_req) != 0) {
            throw std::runtime_error("DRM_IOCTL_MODE_CREATE_DUMB failed");
        }
        buf.handle = create_req.handle;
        buf.pitch = create_req.pitch;
        buf.size = create_req.size;

        if (drmModeAddFB(fd_, width_, height_, 16, bpp_, buf.pitch, buf.handle,
                         &buf.fb_id) != 0) {
            throw std::runtime_error(std::string("drmModeAddFB failed: ") +
                                     std::strerror(errno));
        }

        drm_mode_map_dumb map_req;
        std::memset(&map_req, 0, sizeof(map_req));
        map_req.handle = buf.handle;
        if (ioctl(fd_, DRM_IOCTL_MODE_MAP_DUMB, &map_req) != 0) {
            throw std::runtime_error("DRM_IOCTL_MODE_MAP_DUMB failed");
        }
        buf.map = static_cast<unsigned char*>(
            mmap(nullptr, buf.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                 fd_, map_req.offset));
        if (buf.map == MAP_FAILED) {
            buf.map = nullptr;
            throw std::runtime_error("DRM dumb buffer mmap failed");
        }
        std::memset(buf.map, 0, buf.size);
    }

    int fd_;
    drmModeRes* res_;
    drmModeConnector* conn_;
    drmModeCrtc* old_crtc_;
    drmModeModeInfo mode_;
    DumbBuffer buffers_[3];
    uint32_t bpp_ = 16;
    int width_;
    int height_;
    uint32_t crtc_id_;
    uint32_t connector_id_;
    int current_;
    int pending_;
    int requested_w_;
    int requested_h_;
    std::string scale_mode_;
    bool maps_ready_ = false;
    int map_src_w_ = 0;
    int map_src_h_ = 0;
    int dst_x_ = 0;
    int dst_y_ = 0;
    int dst_w_ = 0;
    int dst_h_ = 0;
    int draw_x0_ = 0;
    int draw_y0_ = 0;
    int draw_w_ = 0;
    int draw_h_ = 0;
    std::vector<int> x_map_;
    std::vector<int> y_map_;
    cv::Mat scaled_;
    cv::Mat bgr565_;
};

struct Args {
    int camera = 0;
    int frames = 0;
    int capture_w = CAPTURE_W;
    int capture_h = CAPTURE_H;
    int print_every = 0;
    int max_candidates = 100;
    bool profile = false;
    bool headless = false;
    float score_thresh = 0.1f;
    float nms_thresh = 0.3f;
    bool linear_resize = false;
    std::string fbdev = "/dev/fb0";
    int fb_page = -2;
    std::string display = "drm";
    std::string drm_card = "/dev/dri/card0";
    int drm_w = 1920;
    int drm_h = 1080;
    std::string drm_scale = "fit";
};

void usage(const char* prog) {
    std::printf(
        "Usage: %s [--profile] [--headless] [--frames N] [--camera N]\n"
        "          [--capture-width W] [--capture-height H]\n"
        "          [--print-every N] [--max-candidates N]\n"
        "          [--score-thresh X] [--nms-thresh X]\n"
        "          [--resize-interp nearest|linear]\n"
        "          [--display drm|fb] [--drm-card /dev/dri/card0] [--fbdev /dev/fb0]\n"
        "          [--drm-mode 1920x1080|preferred] [--drm-scale stretch|fit|fill|center]\n"
        "          [--fb-page current|0|1|all]\n",
        prog);
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto require_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--profile") {
            args.profile = true;
        } else if (a == "--headless") {
            args.headless = true;
        } else if (a == "--frames") {
            args.frames = std::atoi(require_value("--frames"));
        } else if (a == "--camera") {
            args.camera = std::atoi(require_value("--camera"));
        } else if (a == "--capture-width") {
            args.capture_w = std::atoi(require_value("--capture-width"));
        } else if (a == "--capture-height") {
            args.capture_h = std::atoi(require_value("--capture-height"));
        } else if (a == "--print-every") {
            args.print_every = std::atoi(require_value("--print-every"));
        } else if (a == "--max-candidates") {
            args.max_candidates = std::atoi(require_value("--max-candidates"));
        } else if (a == "--score-thresh") {
            args.score_thresh = std::atof(require_value("--score-thresh"));
        } else if (a == "--nms-thresh") {
            args.nms_thresh = std::atof(require_value("--nms-thresh"));
        } else if (a == "--fbdev") {
            args.fbdev = require_value("--fbdev");
        } else if (a == "--display") {
            args.display = require_value("--display");
            if (args.display != "drm" && args.display != "fb") {
                std::fprintf(stderr, "invalid --display: %s\n", args.display.c_str());
                std::exit(2);
            }
        } else if (a == "--drm-card") {
            args.drm_card = require_value("--drm-card");
        } else if (a == "--drm-mode") {
            std::string v(require_value("--drm-mode"));
            if (v == "preferred") {
                args.drm_w = 0;
                args.drm_h = 0;
            } else {
                size_t x = v.find('x');
                if (x == std::string::npos) {
                    std::fprintf(stderr, "invalid --drm-mode: %s\n", v.c_str());
                    std::exit(2);
                }
                args.drm_w = std::atoi(v.substr(0, x).c_str());
                args.drm_h = std::atoi(v.substr(x + 1).c_str());
                if (args.drm_w <= 0 || args.drm_h <= 0) {
                    std::fprintf(stderr, "invalid --drm-mode: %s\n", v.c_str());
                    std::exit(2);
                }
            }
        } else if (a == "--drm-scale") {
            args.drm_scale = require_value("--drm-scale");
            if (args.drm_scale != "stretch" && args.drm_scale != "fit" &&
                args.drm_scale != "fill" && args.drm_scale != "center") {
                std::fprintf(stderr, "invalid --drm-scale: %s\n",
                             args.drm_scale.c_str());
                std::exit(2);
            }
        } else if (a == "--fb-page") {
            std::string v(require_value("--fb-page"));
            if (v == "current") {
                args.fb_page = -2;
            } else if (v == "all") {
                args.fb_page = -1;
            } else {
                args.fb_page = std::atoi(v.c_str());
            }
        } else if (a == "--resize-interp") {
            std::string v(require_value("--resize-interp"));
            if (v == "linear") {
                args.linear_resize = true;
            } else if (v == "nearest") {
                args.linear_resize = false;
            } else {
                std::fprintf(stderr, "invalid --resize-interp: %s\n", v.c_str());
                std::exit(2);
            }
        } else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            std::exit(2);
        }
    }
    return args;
}

void draw_boxes_and_overlay(cv::Mat* frame, const std::vector<Candidate>& boxes,
                            double display_total_ms) {
    for (size_t i = 0; i < boxes.size(); ++i) {
        int x1 = std::max(0, std::min(frame->cols - 1, static_cast<int>(boxes[i].x1 + 0.5f)));
        int y1 = std::max(0, std::min(frame->rows - 1, static_cast<int>(boxes[i].y1 + 0.5f)));
        int x2 = std::max(0, std::min(frame->cols - 1, static_cast<int>(boxes[i].x2 + 0.5f)));
        int y2 = std::max(0, std::min(frame->rows - 1, static_cast<int>(boxes[i].y2 + 0.5f)));
        cv::rectangle(*frame, cv::Point(x1, y1), cv::Point(x2, y2),
                      cv::Scalar(0, 255, 0), 1);

        char label[64];
        std::snprintf(label, sizeof(label), "pedestrian %.2f", boxes[i].score);
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                             0.45, 1, &baseline);
        int label_x = std::max(0, std::min(x1, frame->cols - text_size.width - 2));
        int label_y = y1 - 4;
        if (label_y - text_size.height - baseline < 0) {
            label_y = std::min(frame->rows - 1, y1 + text_size.height + baseline + 4);
        }
        cv::rectangle(*frame,
                      cv::Point(label_x, label_y - text_size.height - baseline),
                      cv::Point(label_x + text_size.width + 2, label_y + baseline),
                      cv::Scalar(0, 255, 0), -1);
        cv::putText(*frame, label, cv::Point(label_x + 1, label_y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 0),
                    1, cv::LINE_AA);
    }

    char line[192];
    std::snprintf(line, sizeof(line),
                  "FPS %.1f  %.1f ms",
                  display_total_ms > 0.0 ? 1000.0 / display_total_ms : 0.0,
                  display_total_ms);
    cv::putText(*frame, line, cv::Point(0, 18), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    const int resize_interp = args.linear_resize ? cv::INTER_LINEAR : cv::INTER_NEAREST;

    std::printf("C++ AOD+YOLO camera\n");
    std::printf("camera=%d capture=%dx%d resize=%s frames=%d headless=%d display=%s\n",
                args.camera, args.capture_w, args.capture_h,
                args.linear_resize ? "linear" : "nearest", args.frames,
                args.headless ? 1 : 0, args.display.c_str());

    cv::VideoCapture cap(args.camera);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, args.capture_w);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, args.capture_h);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "failed to open camera %d\n", args.camera);
        return 1;
    }

    FramebufferDisplay* fb = nullptr;
    KmsDisplay* kms = nullptr;
    try {
        if (!args.headless) {
            if (args.display == "drm") {
                kms = new KmsDisplay(args.drm_card, args.drm_w, args.drm_h,
                                     args.drm_scale);
            } else {
                fb = new FramebufferDisplay(args.fbdev, args.fb_page);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "display init failed: %s\n", e.what());
        return 1;
    }

    load_model_library("../libdpumodelaodnet_240x320.so");
    load_model_library("../libdpumodeltf_yolov3_tiny_1class.so");

    dpuOpen();
    DPUKernel* aod_kernel = dpuLoadKernel(AOD_KERNEL_NAME);
    DPUTask* aod_task = dpuCreateTask(aod_kernel, 0);
    DPUKernel* yolo_kernel = dpuLoadKernel(YOLO_KERNEL_NAME);
    DPUTask* yolo_task = dpuCreateTask(yolo_kernel, 0);

    int aod_input_size = dpuGetInputTensorSize(aod_task, AOD_INPUT_NODE);
    int aod_output_size = dpuGetOutputTensorSize(aod_task, AOD_OUTPUT_NODE);
    int yolo_input_size = dpuGetInputTensorSize(yolo_task, YOLO_INPUT_NODE);
    int yolo_out1_size = dpuGetOutputTensorSize(yolo_task, YOLO_OUTPUT_NODE1);
    int yolo_out2_size = dpuGetOutputTensorSize(yolo_task, YOLO_OUTPUT_NODE2);

    std::printf("AOD input=%d output=%d\n", aod_input_size, aod_output_size);
    std::printf("YOLO input=%d out1=%d out2=%d\n", yolo_input_size,
                yolo_out1_size, yolo_out2_size);

    std::vector<float> aod_input(aod_input_size);
    std::vector<float> aod_output(aod_output_size);
    std::vector<float> yolo_input(yolo_input_size);
    std::vector<float> yolo_out1(yolo_out1_size);
    std::vector<float> yolo_out2(yolo_out2_size);

    cv::Mat frame;
    cv::Mat aod_bgr(AOD_H, AOD_W, CV_8UC3);
    cv::Mat dehazed_bgr(AOD_H, AOD_W, CV_8UC3);
    cv::Mat yolo_bgr(YOLO_RESIZED_H, YOLO_RESIZED_W, CV_8UC3);

    const float anchors[] = {
        10.0f, 14.0f, 23.0f, 27.0f, 37.0f, 58.0f,
        81.0f, 82.0f, 135.0f, 169.0f, 344.0f, 319.0f};
    const float anchors1[] = {anchors[6], anchors[7], anchors[8],
                              anchors[9], anchors[10], anchors[11]};
    const float anchors2[] = {anchors[2], anchors[3], anchors[4],
                              anchors[5], anchors[6], anchors[7]};
    const float input_shape[] = {416.0f, 416.0f};

    ProfileWindow profiler(PROFILE_WINDOW);
    int frame_idx = 0;
    double last_total_ms = 0.0;
    while (!g_stop) {
        StageSample s;
        double t_total0 = now_ms();

        double t0 = now_ms();
        if (!cap.read(frame) || frame.empty()) {
            continue;
        }
        s.capture = now_ms() - t0;

        t0 = now_ms();
        cv::resize(frame, aod_bgr, cv::Size(AOD_W, AOD_H), 0.0, 0.0, resize_interp);
        bgr_u8_to_rgb_f32_clamp(aod_bgr, aod_input.data());
        s.aod_pre = now_ms() - t0;

        t0 = now_ms();
        dpuSetInputTensorInHWCFP32(aod_task, AOD_INPUT_NODE, aod_input.data(),
                                   aod_input_size);
        dpuRunTask(aod_task);
        dpuGetOutputTensorInHWCFP32(aod_task, AOD_OUTPUT_NODE, aod_output.data(),
                                    aod_output_size);
        s.aod_dpu = now_ms() - t0;

        t0 = now_ms();
        aod_post_rgb_f32_to_bgr_u8(aod_output.data(), aod_input.data(), &dehazed_bgr);
        s.aod_post = now_ms() - t0;

        t0 = now_ms();
        cv::resize(dehazed_bgr, yolo_bgr, cv::Size(YOLO_RESIZED_W, YOLO_RESIZED_H),
                   0.0, 0.0, resize_interp);
        yolo_resized_bgr_to_letterbox_rgb_f32(yolo_bgr, yolo_input.data());
        s.yolo_pre = now_ms() - t0;

        t0 = now_ms();
        dpuSetInputTensorInHWCFP32(yolo_task, YOLO_INPUT_NODE, yolo_input.data(),
                                   yolo_input_size);
        dpuRunTask(yolo_task);
        dpuGetOutputTensorInHWCFP32(yolo_task, YOLO_OUTPUT_NODE1, yolo_out1.data(),
                                    yolo_out1_size);
        dpuGetOutputTensorInHWCFP32(yolo_task, YOLO_OUTPUT_NODE2, yolo_out2.data(),
                                    yolo_out2_size);
        s.yolo_dpu = now_ms() - t0;

        t0 = now_ms();
        float image_shape[] = {static_cast<float>(frame.rows),
                               static_cast<float>(frame.cols)};
        Candidate out[256];
        int out_count = yolo_postprocess_1class(
            yolo_out1.data(), 13, 13, anchors1, yolo_out2.data(), 26, 26, anchors2,
            input_shape, image_shape, args.score_thresh, args.nms_thresh,
            args.max_candidates, out, 256);
        std::vector<Candidate> boxes(out, out + out_count);
        s.yolo_post = now_ms() - t0;

        t0 = now_ms();
        s.total = now_ms() - t_total0;
        double display_total_ms = last_total_ms > 0.0 ? last_total_ms : s.total;
        draw_boxes_and_overlay(&frame, boxes, display_total_ms);
        s.draw = now_ms() - t0;

        t0 = now_ms();
        if (fb) {
            fb->show(frame);
        } else if (kms) {
            kms->show(frame);
        }
        s.display = now_ms() - t0;
        s.total = now_ms() - t_total0;
        last_total_ms = s.total;

        profiler.add(s);
        ++frame_idx;

        if (args.profile && frame_idx % PROFILE_WINDOW == 0) {
            profiler.print(frame_idx);
        }
        if (args.print_every > 0 && frame_idx % args.print_every == 0) {
            std::printf("frame=%d total=%.2fms capture=%.2fms aod_pre=%.2fms "
                        "aod_conv=%.2fms aod_post=%.2fms yolo_pre=%.2fms "
                        "yolo_conv=%.2fms yolo_post=%.2fms draw=%.2fms "
                        "display=%.2fms boxes=%d\n",
                        frame_idx, s.total, s.capture, s.aod_pre, s.aod_dpu,
                        s.aod_post, s.yolo_pre, s.yolo_dpu, s.yolo_post,
                        s.draw, s.display, out_count);
        }
        if (args.frames > 0 && frame_idx >= args.frames) {
            break;
        }
    }

    delete fb;
    delete kms;
    dpuDestroyTask(aod_task);
    dpuDestroyTask(yolo_task);
    dpuDestroyKernel(aod_kernel);
    dpuDestroyKernel(yolo_kernel);
    dpuClose();
    return 0;
}

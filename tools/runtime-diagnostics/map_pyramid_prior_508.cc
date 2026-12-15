#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaoptflow.hpp>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {
cv::Point2f pixel(const YAML::Node &node) {
    return {node[0].as<float>(), node[1].as<float>()};
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: prior_508 PLAN.json OUTPUT.csv");
        const auto plan = YAML::LoadFile(argv[1]);
        const auto clahe = cv::cuda::createCLAHE(3.,{21,21});
        std::map<int,cv::cuda::GpuMat> images;
        for (const auto &image : plan["images"]) {
            const auto grey = cv::imread(image["path"].as<std::string>(),cv::IMREAD_GRAYSCALE);
            if (grey.empty()) throw std::runtime_error("Archived bag image is missing");
            auto &gpu = images[image["id"].as<int>()];
            gpu.upload(grey);
            clahe->apply(gpu,gpu);
        }
        constexpr const char *names[]{"A1","A3","T1","T3","N1","N3"};
        std::array<cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow>,6> flows;
        for (size_t i=0;i<flows.size();++i)
            flows[i]=cv::cuda::SparsePyrLKOpticalFlow::create({21,21},i%2 ? 3 : 1,30,i<4);
        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("Cannot open prior 508 results");
        output << std::setprecision(17) << "frame_id,previous_frame_id,sensor_time,point_order,landmark_id,"
            "experiment_group,seed_provenance,previous_pixel_x,previous_pixel_y,initial_pixel_x,initial_pixel_y,"
            "forward_status,reverse_status,forward_pixel_x,forward_pixel_y,reverse_pixel_x,reverse_pixel_y,"
            "forward_backward_error,border_valid,accepted,old_a1_accepted,old_a1_forward_delta_px,old_a1_reverse_delta_px\n";
        for (const auto &frame : plan["frames"]) {
            const int now=frame["frame_id"].as<int>(), prev=frame["previous_id"].as<int>();
            const auto &first=images.at(prev),&second=images.at(now);
            const auto inputs=frame["inputs"];
            for (size_t i=0;i<flows.size();++i) {
                std::vector<cv::Point2f> source,initial;
                const char *seed_key=i<2 ? "ins" : i<4 ? "fixed" : "previous";
                const auto lineage=i<2 ? "logged_ins_seed" : i<4 ?
                    frame["t_provenance"].as<std::string>() : "unseeded";
                for (const auto &p: inputs) {
                    source.push_back(pixel(p["previous"]));
                    initial.push_back(pixel(p[seed_key]));
                }
                cv::cuda::GpuMat from(source),to(initial),forward,reverse,back;
                flows[i]->calc(first,second,from,to,forward);
                if (i<4) back=from;
                flows[i]->calc(second,first,to,back,reverse);
                std::vector<cv::Point2f> measured,returned;
                std::vector<unsigned char> f,r;
                to.download(measured);
                back.download(returned);
                forward.download(f);
                reverse.download(r);
                for (size_t j=0;j<source.size();++j) {
                    const auto &p=inputs[j];
                    const auto &x=measured[j], &y=returned[j];
                    const double fb=cv::norm(y-source[j]);
                    const bool border=!(x.x<5 || x.y<5 || x.x>second.cols-5 || x.y>second.rows-5);
                    output << now << ',' << prev << ',' << frame["sensor_time"].as<double>() << ','
                        << p["order"].as<int>() << ',' << p["landmark_id"].as<unsigned>() << ',' << names[i] << ','
                        << lineage << ',' << source[j].x << ',' << source[j].y << ',' << initial[j].x << ','
                        << initial[j].y << ',' << int(f[j]) << ',' << int(r[j]) << ',' << x.x << ',' << x.y << ','
                        << y.x << ',' << y.y << ',' << fb << ',' << border << ','
                        << (f[j] && r[j] && border && fb<.5) << ',' << p["old_a1"].as<int>() << ',';
                    if (i==0 && f[j]) output << cv::norm(x-pixel(p["old_forward"]));
                    output << ',';
                    if (i==0 && r[j]) output << cv::norm(y-pixel(p["old_reverse"]));
                    output << '\n';
                }
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

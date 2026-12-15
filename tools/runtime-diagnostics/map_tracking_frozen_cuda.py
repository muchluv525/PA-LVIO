"""Build an isolated factorial CUDA seed check from the archived image audit helper."""
import argparse
from pathlib import Path


def generate(original, destination):
    source=original.read_text(encoding="utf-8")
    def patch(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f"Expected one existing standalone audit section: {old}")
        source=source.replace(old,new)
    patch('dir / "frame_pair_cuda.csv"','dir / "historical_cohort_cuda.csv"')
    patch('cam_q_y,cam_q_z,cam_q_w\\n','cam_q_y,cam_q_z,cam_q_w,ins_translation_seed_shift_px\\n')
    patch('''    std::array<cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow>, 2> lk{
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 1, 30, true),
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 3, 30, true)};''','''    std::array<cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow>, 4> lk{
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 1, 30, true),
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 3, 30, true),
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 1, 30, false),
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 3, 30, false)};
    const std::array<const char *,4> names{"full_pose","fixed_center","rotation_only","unseeded"};''')
    patch('''        for (int mode : {0, 1}) {''','''        if (entry["observation_frame_id"].as<unsigned>() != 3872) continue;
        for (int trial = 0; trial < 8; ++trial) {
            const int mode = trial / 2;
            const int pyramid = trial % 2;
            const int object = (mode == 3 ? 2 : 0) + pyramid;''')
    patch('''                cv::Point2f prediction;
                if (mode == 0) {
                    prediction = camera->cam2pixel(r1.inverse() * (world - p1));
                } else {
                    std::vector<cv::Point2f> rectified{cursor};
                    camera->undistortPoints(rectified);
                    prediction = camera->cam2pixel(r1.inverse() * (r0 * camera->pixel2cam(rectified[0])));
                }
                camera->distortPoint(prediction);''','''                const auto p0 = vector(source["p"]);
                const auto project_world = [&](const Eigen::Vector3d &position) {
                    auto pixel = camera->cam2pixel(r1.inverse() * (world - position));
                    camera->distortPoint(pixel);
                    return pixel;
                };
                const auto full = project_world(p1), fixed = project_world(p0);
                cv::Point2f prediction = mode == 0 ? full : mode == 1 ? fixed : cursor;
                if (mode == 2) {
                    std::vector<cv::Point2f> rectified{cursor};
                    camera->undistortPoints(rectified);
                    prediction = camera->cam2pixel(r1.inverse() * (r0 * camera->pixel2cam(rectified[0])));
                    camera->distortPoint(prediction);
                }''')
    patch('''                lk[mode]->calc(frames.at(frame0).gpu, frames.at(frame1).gpu, start, match, forward, errors);
                lk[mode]->calc(frames.at(frame1).gpu, frames.at(frame0).gpu, match, start, reverse);''','''                lk[object]->calc(frames.at(frame0).gpu, frames.at(frame1).gpu, start, match, forward, errors);
                cv::cuda::GpuMat returned;
                if (mode != 3) returned = start;
                lk[object]->calc(frames.at(frame1).gpu, frames.at(frame0).gpu, match, returned, reverse);''')
    patch('start.download(reversed);','returned.download(reversed);')
    patch('''"targeted_cuda_recheck," << (mode == 0 ? "map_ins_position" : "reference_ins_rotation")''',
          '''"targeted_cuda_frozen_pose_recheck," << names[mode] << "_l" << (pyramid ? 3 : 1)''')
    patch('(mode == 0 ? 1 : 3)','(pyramid ? 3 : 1)')
    patch("<< r1.w() << '\\n';","<< r1.w() << ',' << cv::norm(full-fixed) << '\\n';")
    destination.write_text(source,encoding="utf-8",newline="\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("existing_cuda_audit",type=Path)
    ap.add_argument("generated_source",type=Path)
    args=ap.parse_args()
    generate(args.existing_cuda_audit,args.generated_source)

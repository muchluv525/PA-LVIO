#include "diagnostics/backend_snapshot.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "Usage: pa_lvio_backend_ablation OUTPUT_DIRECTORY SNAPSHOT.yaml [SNAPSHOT.yaml ...]\n";
        return 2;
    }
    try {
        if (std::string(argv[1]) == "--suite") {
            if (argc != 4) throw std::runtime_error("Usage: pa_lvio_backend_ablation --suite PLAN.yaml OUTPUT_DIRECTORY");
            backend_diag::runFactorSuite(YAML::LoadFile(argv[2]), argv[3]);
            return 0;
        }
        const std::filesystem::path output(argv[1]);
        std::filesystem::create_directories(output);
        std::ofstream summary(output / "ablation_summary.csv");
        std::ofstream states(output / "ablation_states.csv");
        std::ofstream groups(output / "ablation_residual_groups.csv");
        if (!summary || !states || !groups) throw std::runtime_error("could not open ablation CSV outputs");
        backend_diag::ablationHeaders(summary, states, groups);
        for (int i = 2; i < argc; ++i) backend_diag::ablate(YAML::LoadFile(argv[i]), summary, states, groups);
        if (!summary || !states || !groups) throw std::runtime_error("could not write ablation CSV outputs");
    } catch (const std::exception &error) {
        std::cerr << "Ablation failed: " << error.what() << '\n';
        return 1;
    }
}

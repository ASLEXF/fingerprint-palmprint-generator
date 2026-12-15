#include "palm.h"

#include <opencv2/imgcodecs.hpp>

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void show_help() {
    std::cout
        << "usage: palmprint -o <image> [-dpi <n>] [-seed <n>] [-population <name>] [-right] [-layers <dir>]\n"
        << "                 [-height <png>] [-relief <mm>] [-ridge-scale <f>] [-crease-scale <f>]\n"
        << "                 [-no-pores] [-no-creases] [-finger-fit <json>] [-guides <json>]\n"
        << "                 [-dump-creases <json>] [-dump-geometry <json>]\n"
        << "  -o <image>     final palmar image (jpg or png)\n"
        << "  -dpi <n>       pixels per inch (default 250). Below ~265 dpi ridges are drawn\n"
        << "                 at 5 px and come out wider than life. Below ~600 dpi fingertip pores\n"
        << "                 reach only about half the real density. Use 1000 for pore work.\n"
        << "  -seed <n>      pattern seed (default 1)\n"
        << "  -population <name>  statistics to sample patterns and sizes from (default han):\n";
    for (const auto& p : kPopulations) std::cout << "                 " << p.name << ": " << p.note << "\n";
    std::cout
        << "  -right         mirror the left-hand model into a right hand\n"
        << "  -layers <dir>  also write region, orientation, ridge and crease layers\n"
        << "  -ridge-scale <f>  multiply the ridge period (default 0.8, range 0.4-1.5); 1 is the\n"
        << "                 preset's own period, lower gives finer, denser ridges. The 5 px\n"
        << "                 floor still applies at low dpi.\n"
        << "  -crease-scale <f>  multiply the width of all creases: palm lines, finger joints, wrist\n"
        << "                 (default 0.5, range 0.2-1.5)\n"
        << "  -dump-creases <json>  write the crease centre lines and outline as JSON (for the depth editor)\n"
        << "  -dump-geometry <json>  write finger joints, tips and the outline as JSON (warp landmarks)\n"
        << "  -no-pores      leave out the sweat pores (image and height map)\n"
        << "  -no-creases    leave out every crease (palm lines, finger joints, wrist), for a model\n"
        << "                 that has its own; the ridges run on unbroken\n"
        << "  -finger-fit <json>  per-finger phalanx proportions and length multiplier to match a\n"
        << "                 3D model, e.g. {\"middle\":{\"frac\":[0.34,0.34,0.32],\"scale\":0.95}};\n"
        << "                 frac is proximal first (thumb: two values), scale 0.3-1.6; optional\n"
        << "                 \"palm\":{\"width\":w,\"length\":l} (0.6-1.8) scales the whole hand shape\n"
        << "  -guides <json>  lines the ridges follow where they already run within 45 degrees of\n"
        << "                 them (a model's creases mapped into this image); steeper ridges keep\n"
        << "                 crossing. {\"px_per_cm\":p,\"width\":w,\"right\":0|1,\"lines\":[{\"pts\":\n"
        << "                 [[x,y],...],\"reach_cm\":0.2,\"strength\":1}]}, in px of an image of the\n"
        << "                 same seed and fit (any dpi; p and w as -dump-geometry writes them)\n"
        << "  -height <png>  write a 16 bit grey height map for a 3D model (mid grey 32768 = flat)\n"
        << "  -relief <mm>   ridge crest-to-furrow height the height map stands for (default 0.1,\n"
        << "                 an art-direction value, not a measurement); only changes the mm\n"
        << "                 figures printed, not the image\n";
}

// Reads {"<finger>": {"frac": [...], "scale": s}, ..., "palm": {"width": w, "length": l}};
// fingers and fields left out keep the defaults.
bool read_finger_fit(const std::string& path, PalmPrint::FingerFit fit[5], double& palm_width, double& palm_length) {
    const char* names[5] = {"thumb", "index", "middle", "ring", "little"};
    cv::FileStorage fs;
    try {
        fs.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    } catch (const cv::Exception&) {
    }
    if (!fs.isOpened() || !fs.root().isMap()) {
        std::cerr << "cannot read finger fit JSON: " << path << "\n";
        return false;
    }
    for (const auto& key : fs.root().keys()) {
        if (key == "palm") {
            const cv::FileNode node = fs.root()[key];
            for (const char* field : {"width", "length"}) {
                const cv::FileNode v = node[field];
                if (v.empty()) continue;
                const double f = v.real();
                if (!(f >= 0.6 && f <= 1.8)) {
                    std::cerr << "finger fit: palm " << field << " must be in [0.6, 1.8]\n";
                    return false;
                }
                (std::string(field) == "width" ? palm_width : palm_length) = f;
            }
            continue;
        }
        int i = 0;
        while (i < 5 && key != names[i]) ++i;
        if (i == 5) {
            std::cerr << "finger fit: unknown finger " << key << "\n";
            return false;
        }
        const cv::FileNode node = fs.root()[key];
        const cv::FileNode scale = node["scale"];
        if (!scale.empty()) {
            const double s = scale.real();
            if (!(s >= 0.3 && s <= 1.6)) {
                std::cerr << "finger fit: " << key << " scale must be in [0.3, 1.6]\n";
                return false;
            }
            fit[i].scale = s;
        }
        const cv::FileNode frac = node["frac"];
        if (!frac.empty()) {
            const size_t want = i == 0 ? 2 : 3;
            double sum = 0;
            if (!frac.isSeq() || frac.size() != want) {
                std::cerr << "finger fit: " << key << " frac needs " << want << " numbers\n";
                return false;
            }
            for (size_t s = 0; s < want; ++s) {
                const double v = frac[static_cast<int>(s)].real();
                if (!(v > 0.05 && v < 0.9)) {
                    std::cerr << "finger fit: " << key << " frac values must be in (0.05, 0.9)\n";
                    return false;
                }
                fit[i].frac[s] = v;
                sum += v;
            }
            for (size_t s = 0; s < want; ++s) fit[i].frac[s] /= sum;
            fit[i].has_frac = true;
        }
    }
    return true;
}

// Reads {"px_per_cm": p, "width": w, "right": 0|1, "lines": [{"pts": [[x, y], ...],
// "reach_cm": r, "strength": s}, ...]}: lines in px of an image of this seed and fit (its
// px_per_cm and width as -dump-geometry writes them, right = made with -right).
bool read_guides(const std::string& path, std::vector<PalmPrint::Guide>& guides, double& px_per_cm, int& width, bool& right) {
    cv::FileStorage fs;
    try {
        fs.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    } catch (const cv::Exception&) {
    }
    if (!fs.isOpened() || !fs.root().isMap()) {
        std::cerr << "cannot read guides JSON: " << path << "\n";
        return false;
    }
    const cv::FileNode root = fs.root();
    px_per_cm = root["px_per_cm"].empty() ? 0.0 : root["px_per_cm"].real();
    width = root["width"].empty() ? 0 : static_cast<int>(root["width"].real());
    right = !root["right"].empty() && root["right"].real() != 0;
    const cv::FileNode lines = root["lines"];
    if (!(px_per_cm > 0) || width <= 0 || !lines.isSeq()) {
        std::cerr << "guides: need px_per_cm > 0, width > 0 and a \"lines\" array\n";
        return false;
    }
    for (const cv::FileNode& line : lines) {
        PalmPrint::Guide g;
        const cv::FileNode pts = line["pts"];
        if (!line.isMap() || !pts.isSeq() || pts.size() < 2) {
            std::cerr << "guides: every line needs \"pts\" with at least two [x, y] points\n";
            return false;
        }
        for (const cv::FileNode& p : pts) {
            if (!p.isSeq() || p.size() != 2) {
                std::cerr << "guides: points are [x, y]\n";
                return false;
            }
            g.pts.emplace_back(p[0].real(), p[1].real());
        }
        if (!line["reach_cm"].empty()) g.reach_cm = line["reach_cm"].real();
        if (!line["strength"].empty()) g.strength = line["strength"].real();
        if (!(g.reach_cm > 0 && g.reach_cm <= 2.0) || !(g.strength >= 0 && g.strength <= 1.0)) {
            std::cerr << "guides: reach_cm must be in (0, 2] and strength in [0, 1]\n";
            return false;
        }
        guides.push_back(std::move(g));
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string output;
    std::string layers;
    std::string height;
    double relief_mm = 0.1;
    double ridge_scale = 0.8;
    double crease_scale = 0.5;
    bool pores = true;
    bool creases = true;
    PalmPrint::FingerFit fit[5];
    double palm_width = 1, palm_length = 1;
    std::vector<PalmPrint::Guide> guides;
    double guide_px_per_cm = 1;
    int guide_width = 0;
    bool guide_right = false;
    std::string dump_creases;
    std::string dump_geometry;
    int dpi = 250;
    unsigned seed = 1;
    bool right = false;
    const Population* population = &kPopulations[0];

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << flag << "\n";
                show_help();
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            show_help();
            return 0;
        } else if (arg == "-o") {
            output = need("-o");
        } else if (arg == "-dpi") {
            dpi = std::atoi(need("-dpi"));
        } else if (arg == "-seed") {
            // atoi saturates at INT_MAX, which silently merged every larger seed into one.
            const char* text = need("-seed");
            char* end = nullptr;
            errno = 0;
            unsigned long long value = std::strtoull(text, &end, 10);
            if (*text == '-' || end == text || *end != '\0' || errno == ERANGE || value > 0xFFFFFFFFull) {
                std::cerr << "seed must be an integer in 0..4294967295: " << text << "\n";
                return 1;
            }
            seed = static_cast<unsigned>(value);
        } else if (arg == "-population") {
            const char* name = need("-population");
            population = find_population(name);
            if (!population) {
                std::cerr << "unknown population: " << name << "\n";
                show_help();
                return 1;
            }
        } else if (arg == "-right") {
            right = true;
        } else if (arg == "-layers") {
            layers = need("-layers");
        } else if (arg == "-height") {
            height = need("-height");
        } else if (arg == "-crease-scale") {
            const char* text = need("-crease-scale");
            char* end = nullptr;
            errno = 0;
            const double f = std::strtod(text, &end);
            if (end == text || *end != '\0' || errno == ERANGE || !(f >= 0.2 && f <= 1.5)) {
                std::cerr << "crease-scale must be a number in [0.2, 1.5]: " << text << "\n";
                return 1;
            }
            crease_scale = f;
        } else if (arg == "-dump-creases") {
            dump_creases = need("-dump-creases");
        } else if (arg == "-dump-geometry") {
            dump_geometry = need("-dump-geometry");
        } else if (arg == "-no-pores") {
            pores = false;
        } else if (arg == "-no-creases") {
            creases = false;
        } else if (arg == "-finger-fit") {
            const char* path = need("-finger-fit");
            if (!read_finger_fit(path, fit, palm_width, palm_length)) return 1;
        } else if (arg == "-guides") {
            const char* path = need("-guides");
            guides.clear();
            if (!read_guides(path, guides, guide_px_per_cm, guide_width, guide_right)) return 1;
        } else if (arg == "-ridge-scale") {
            const char* text = need("-ridge-scale");
            char* end = nullptr;
            errno = 0;
            const double f = std::strtod(text, &end);
            if (end == text || *end != '\0' || errno == ERANGE || !(f >= 0.4 && f <= 1.5)) {
                std::cerr << "ridge-scale must be a number in [0.4, 1.5]: " << text << "\n";
                return 1;
            }
            ridge_scale = f;
        } else if (arg == "-relief") {
            const char* text = need("-relief");
            char* end = nullptr;
            errno = 0;
            const double mm = std::strtod(text, &end);
            if (end == text || *end != '\0' || errno == ERANGE || !(mm > 0.0 && mm <= 10.0)) {
                std::cerr << "relief must be a number in (0, 10] mm: " << text << "\n";
                return 1;
            }
            relief_mm = mm;
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            show_help();
            return 1;
        }
    }

    if (output.empty() || dpi < 40) {
        show_help();
        return 1;
    }

    // Reject an unsupported extension before spending seconds on generation.
    if (!cv::haveImageWriter(output)) {
        std::cerr << "no image writer for " << output << " (use .jpg or .png)\n";
        return 1;
    }

    try {
        PalmPrint palm(dpi, seed, right, *population);
        palm.set_ridge_scale(ridge_scale);
        palm.set_crease_scale(crease_scale);
        palm.set_pores(pores);
        palm.set_creases(creases);
        for (int i = 0; i < 5; ++i) palm.set_finger_fit(i, fit[i]);
        palm.set_palm_fit(palm_width, palm_length);
        palm.set_guides(guides, guide_px_per_cm, guide_width, guide_right);
        palm.generate();
        if (!palm.save(output)) {
            std::cerr << "failed to write " << output << "\n";
            return 1;
        }
        std::cout << "wrote " << output << "\n";
        if (!layers.empty() && !palm.save_layers(layers)) {
            std::cerr << "failed to write layers in " << layers << "\n";
            return 1;
        }
        if (!dump_creases.empty() && !palm.dump_creases(dump_creases)) {
            std::cerr << "failed to write " << dump_creases << "\n";
            return 1;
        }
        if (!dump_geometry.empty() && !palm.dump_geometry(dump_geometry)) {
            std::cerr << "failed to write " << dump_geometry << "\n";
            return 1;
        }
        if (!height.empty() && !palm.save_height(height, relief_mm)) {
            std::cerr << "failed to write " << height << "\n";
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

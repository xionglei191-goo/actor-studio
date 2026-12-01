// Convert studio strand data (SHC1, centimetres) to a vertex-width Alembic groom.
// Build with the Alembic and Imath SDKs distributed with the installed UE editor.
#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace abc = Alembic::Abc;
namespace geo = Alembic::AbcGeom;
namespace ogawa = Alembic::AbcCoreOgawa;

struct FileHeader { uint32_t magic; int32_t strands, vertices; };
struct Strand { int32_t count, group, guide; };
struct Point { float x, y, z, width; };
static_assert(sizeof(FileHeader) == 12 && sizeof(Strand) == 12 && sizeof(Point) == 16);

void describe(const abc::IObject& object)
{
    if (geo::ICurves::matches(object.getHeader())) {
        const geo::ICurves curves(object, abc::kWrapExisting);
        const auto& schema = curves.getSchema();
        const auto sample = schema.getValue();
        const auto widths = schema.getWidthsParam();
        std::cout << object.getFullName() << " strands=" << sample.getCurvesNumVertices()->size()
                  << " points=" << sample.getPositions()->size();
        if (widths.valid()) {
            const auto values = widths.getExpandedValue().getVals();
            const char* scope = widths.getScope() == geo::kVertexScope ? "vertex"
                              : widths.getScope() == geo::kConstantScope ? "constant"
                              : widths.getScope() == geo::kUniformScope ? "uniform" : "other";
            std::cout << " width_scope=" << scope
                      << " width_count=" << values->size();
            if (values->size()) {
                const auto range = std::minmax_element(values->get(), values->get() + values->size());
                std::cout << " min=" << *range.first << " max=" << *range.second;
            }
        }
        std::cout << '\n';
    }
    for (size_t i = 0; i < object.getNumChildren(); ++i) describe(object.getChild(i));
}

void write_curves(const char* input, const char* output)
{
    std::ifstream file(input, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    FileHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (header.magic != 0x31434853 || header.strands <= 0 || header.vertices <= 0
        || std::filesystem::file_size(input) != 12ULL + 12ULL * header.strands + 16ULL * header.vertices)
        throw std::runtime_error("Invalid studio strand file");
    std::vector<Strand> strands(header.strands);
    file.read(reinterpret_cast<char*>(strands.data()), strands.size() * sizeof(Strand));
    std::vector<int32_t> counts, groups, guides;
    for (const auto& strand : strands) {
        if (strand.count < 2) throw std::runtime_error("Invalid strand point count");
        counts.push_back(strand.count);
        groups.push_back(strand.group);
        guides.push_back(strand.guide);
    }
    if (std::accumulate(counts.begin(), counts.end(), int64_t(0)) != header.vertices)
        throw std::runtime_error("Strand and vertex counts disagree");
    std::vector<Point> points(header.vertices);
    file.read(reinterpret_cast<char*>(points.data()), points.size() * sizeof(Point));
    std::vector<Imath::V3f> positions;
    std::vector<float> widths;
    positions.reserve(points.size());
    widths.reserve(points.size());
    for (const auto& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)
            || !std::isfinite(point.width) || point.width < 0) throw std::runtime_error("Invalid vertex");
        positions.emplace_back(point.x, point.y, point.z);
        widths.push_back(point.width);
    }
    abc::OArchive archive(ogawa::WriteArchive(), output);
    geo::OCurves groom(archive.getTop(), "StudioHair");
    geo::OCurvesSchema::Sample sample(abc::P3fArraySample(positions), abc::Int32ArraySample(counts),
                                       geo::kLinear, geo::kNonPeriodic);
    sample.setBasis(geo::kNoBasis);
    sample.setWidths(geo::OFloatGeomParam::Sample(abc::FloatArraySample(widths), geo::kVertexScope));
    groom.getSchema().set(sample);
    auto attributes = groom.getSchema().getArbGeomParams();
    geo::OInt32GeomParam group_param(attributes, "groom_group_id", false, geo::kUniformScope, 1);
    group_param.set(geo::OInt32GeomParam::Sample(abc::Int32ArraySample(groups), geo::kUniformScope));
    if (std::any_of(guides.begin(), guides.end(), [](int32_t value) { return value != 0; })) {
        geo::OInt32GeomParam guide_param(attributes, "groom_guide", false, geo::kUniformScope, 1);
        guide_param.set(geo::OInt32GeomParam::Sample(abc::Int32ArraySample(guides), geo::kUniformScope));
    }
}

int main(int argc, char** argv)
{
    try {
        if (argc == 3 && std::string(argv[1]) == "--inspect") {
            abc::IArchive archive(ogawa::ReadArchive(), argv[2]);
            describe(archive.getTop());
        } else if (argc == 3) {
            write_curves(argv[1], argv[2]);
        } else {
            std::cerr << "groom_alembic <input.curves> <output.abc> | --inspect <input.abc>\n";
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

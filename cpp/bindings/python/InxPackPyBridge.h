#pragma once
#include "BufferPyView.h"
#include <platform/filesystem/InxPack.h>
#include <platform/filesystem/InxPath.h>
#include <platform/filesystem/VfsMount.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <utility>

namespace infernux::binding
{
namespace py = pybind11;

struct MappedSlicePyView
{
    vfs::VfsMappedSlice slice;
};

inline py::object VfsStatToPython(const std::optional<vfs::VfsEntryStat> &stat)
{
    if (!stat)
        return py::none();
    py::dict d;
    d["virtual_path"] = stat->virtualPath;
    d["mount_id"] = stat->mountId;
    d["raw_bytes"] = stat->rawBytes;
    d["stored_bytes"] = stat->storedBytes;
    d["archive_file_offset"] = stat->archiveFileOffset;
    d["alignment"] = stat->alignment;
    d["compressed"] = stat->compressed;
    d["memory_mapped"] = stat->memoryMapped;
    return std::move(d);
}

inline py::dict InxPackManifestToPython(const inxpack::Manifest &manifest)
{
    py::dict result;
    result["format"] = "infernux-native-inxpack";
    result["codec"] = "zstd-or-store";
    result["file_count"] = manifest.entries.size();
    result["raw_bytes"] = manifest.rawBytes;
    result["stored_bytes"] = manifest.storedBytes;
    result["payload_bytes"] = manifest.payloadBytes;
    result["archive_bytes"] = manifest.archiveBytes;
    const auto checksum = inxpack::HashToHex(manifest.archiveHash);
    if (manifest.textHeader)
        result["archive_xxh64"] = checksum.substr(0, 16);
    else
        result["archive_sha256"] = checksum;
    result["text_header"] = manifest.textHeader ? py::object(py::bytes(*manifest.textHeader)) : py::object(py::none());
    py::list files;
    for (const auto &entry : manifest.entries) {
        py::dict item;
        item["path"] = entry.path;
        item["offset"] = entry.offset;
        item["stored_bytes"] = entry.storedBytes;
        item["raw_bytes"] = entry.rawBytes;
        item["codec"] = inxpack::CodecName(entry.codec);
        item["alignment"] = entry.alignment;
        files.append(std::move(item));
    }
    result["files"] = std::move(files);
    return result;
}

inline std::vector<inxpack::Source> InxPackSourcesFromPython(py::handle value, std::vector<py::buffer_info> &pins)
{
    if (!py::isinstance<py::sequence>(value) || py::isinstance<py::str>(value))
        throw std::invalid_argument("InxPack sources require (logical_path, file_path or contiguous buffer) pairs");
    const py::sequence sequence = py::reinterpret_borrow<py::sequence>(value);
    std::vector<inxpack::Source> sources;
    sources.reserve(sequence.size());
    for (const py::handle item : sequence) {
        if (!py::isinstance<py::sequence>(item) || py::isinstance<py::str>(item))
            throw std::invalid_argument("InxPack source entry must be a two-value sequence");
        const py::sequence pair = py::reinterpret_borrow<py::sequence>(item);
        if (pair.size() != 2)
            throw std::invalid_argument("InxPack source entry requires a logical path and file path or memory buffer");
        const auto path = py::cast<std::string>(pair[0]);
        if (py::isinstance<py::str>(pair[1])) {
            sources.push_back({path, ToFsPath(py::cast<std::string>(pair[1]))});
        } else {
            auto info = bindings::ContiguousBuffer(pair[1]);
            sources.push_back({path, inxpack::MemorySource{static_cast<const uint8_t *>(info.ptr),
                                                           static_cast<size_t>(info.size * info.itemsize)}});
            pins.push_back(std::move(info));
        }
    }
    return sources;
}

inline std::vector<std::string> InxPackAllowedRootsFromPython(py::handle value)
{
    if (value.is_none())
        return {};
    if (!py::isinstance<py::sequence>(value) || py::isinstance<py::str>(value))
        throw std::invalid_argument("InxPack allowed_roots must be a sequence or None");
    const py::sequence sequence = py::reinterpret_borrow<py::sequence>(value);
    std::vector<std::string> roots;
    roots.reserve(sequence.size());
    for (const py::handle item : sequence)
        roots.push_back(py::cast<std::string>(item));
    return roots;
}

inline inxpack::WriteOptions InxPackWriteOptionsFromPython(py::handle compressionLevel, const std::string &profile,
                                                           bool pageAlign = false, bool forceStore = false)
{
    inxpack::WriteOptions options;
    options.pageAlign = pageAlign;
    options.forceStore = forceStore;
    if (profile == "development")
        options.profile = inxpack::CompressionProfile::Development;
    else if (profile == "release")
        options.profile = inxpack::CompressionProfile::Release;
    else
        throw std::invalid_argument("InxPack compression profile must be 'development' or 'release'");

    if (!compressionLevel.is_none()) {
        options.compressionLevel = py::cast<int>(compressionLevel);
        inxpack::ValidateCompressionLevel(options.compressionLevel);
    }
    return options;
}

inline void BindPackFunctions(py::module_ &m)
{
    m.def("_inxpack_header_reservation", &inxpack::TextHeaderReservationBytes, py::arg("header_bytes"));
    m.def(
        "_inxpack_write",
        [](py::handle sources, const std::string &destination, py::handle compressionLevel, const std::string &profile,
           std::string textHeader, bool pageAlign, bool forceStore) {
            std::vector<py::buffer_info> pins;
            auto sourceFiles = InxPackSourcesFromPython(sources, pins);
            const auto destinationPath = ToFsPath(destination);
            auto options = InxPackWriteOptionsFromPython(compressionLevel, profile, pageAlign, forceStore);
            if (!textHeader.empty())
                options.textHeader = std::make_shared<const std::string>(std::move(textHeader));
            inxpack::Manifest manifest;
            {
                // The caller pins borrowed buffers until this synchronous IO
                // finishes; file/hash/compression work does not hold the GIL.
                py::gil_scoped_release release;
                manifest = inxpack::Write(destinationPath, std::move(sourceFiles), options);
            }
            return InxPackManifestToPython(manifest);
        },
        py::arg("sources"), py::arg("destination"), py::arg("compression_level") = py::none(),
        py::arg("profile") = "development", py::arg("text_header") = "", py::arg("page_align") = false,
        py::arg("force_store") = false,
        "Write native InxPack from file paths or borrowed contiguous buffers, optionally page-aligned.");
    m.def(
        "_inxpack_read_manifest",
        [](const std::string &path) {
            inxpack::Manifest manifest;
            {
                py::gil_scoped_release release;
                manifest = inxpack::ReadManifest(ToFsPath(path));
            }
            return InxPackManifestToPython(manifest);
        },
        py::arg("path"), "Read the native InxPack header and directory.");
    m.def(
        "_inxpack_extract",
        [](const std::string &path, const std::string &destination, py::handle allowedRoots) {
            const auto roots = InxPackAllowedRootsFromPython(allowedRoots);
            inxpack::Manifest manifest;
            {
                py::gil_scoped_release release;
                manifest = inxpack::Extract(ToFsPath(path), ToFsPath(destination), roots);
            }
            return InxPackManifestToPython(manifest);
        },
        py::arg("path"), py::arg("destination"), py::arg("allowed_roots") = py::none(),
        "Validate and extract a native InxPack with an optional allowed root filter.");
    m.def(
        "_inxpack_read_entry",
        [](const std::string &path, const std::string &entryPath) {
            std::vector<uint8_t> bytes;
            {
                py::gil_scoped_release release;
                bytes = inxpack::ReadEntry(ToFsPath(path), entryPath);
            }
            return py::bytes(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        },
        py::arg("path"), py::arg("entry_path"), "Read and decode one native InxPack entry.");

    if (auto *existingSlice = py::detail::get_type_info(typeid(MappedSlicePyView))) {
        m.attr("_VfsMappedSlice") =
            py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject *>(existingSlice->type));
    } else {
        py::class_<MappedSlicePyView, std::shared_ptr<MappedSlicePyView>>(m, "_VfsMappedSlice", py::module_local(),
                                                                          py::buffer_protocol())
            .def_buffer([](MappedSlicePyView &view) {
                return py::buffer_info(const_cast<uint8_t *>(view.slice.data), sizeof(uint8_t),
                                       py::format_descriptor<uint8_t>::format(), 1,
                                       {static_cast<py::ssize_t>(view.slice.bytes)}, {sizeof(uint8_t)}, true);
            });
    }
    if (auto *existingRegistry = py::detail::get_type_info(typeid(vfs::VfsRegistry))) {
        m.attr("_VfsRegistry") =
            py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject *>(existingRegistry->type));
    } else {
        py::class_<vfs::VfsRegistry>(m, "_VfsRegistry", py::module_local())
            .def(py::init<>())
            .def(
                "mount_directory",
                [](vfs::VfsRegistry &reg, const std::string &mountPoint, const std::string &hostRoot, int priority,
                   const std::string &mountId) {
                    py::gil_scoped_release release;
                    return reg.MountLooseDirectory(mountPoint, ToFsPath(hostRoot), priority, mountId);
                },
                py::arg("mount_point"), py::arg("host_root"), py::arg("priority") = 0, py::arg("mount_id") = "")
            .def(
                "mount_inxpack",
                [](vfs::VfsRegistry &reg, const std::string &mountPoint, const std::string &archivePath, int priority,
                   bool enableMmap, const std::string &mountId) {
                    py::gil_scoped_release release;
                    return reg.MountInxPack(mountPoint, ToFsPath(archivePath), priority, enableMmap, mountId);
                },
                py::arg("mount_point"), py::arg("archive_path"), py::arg("priority") = 0, py::arg("enable_mmap") = true,
                py::arg("mount_id") = "")
            .def("unmount", &vfs::VfsRegistry::Unmount, py::arg("mount_id"))
            .def("clear", &vfs::VfsRegistry::Clear)
            .def("exists", &vfs::VfsRegistry::Exists, py::arg("virtual_path"))
            .def(
                "stat",
                [](const vfs::VfsRegistry &reg, const std::string &vp) -> py::object {
                    const auto opened = reg.Open(vp);
                    if (!opened)
                        return py::none();
                    auto result = py::cast<py::dict>(VfsStatToPython(opened->stat));
                    result["generation"] = opened->generation;
                    return result;
                },
                py::arg("virtual_path"))
            .def("list_entries", &vfs::VfsRegistry::ListEntries, py::arg("prefix") = "")
            .def(
                "read_range",
                [](const vfs::VfsRegistry &reg, const std::string &vp, uint64_t offset, size_t length) {
                    std::string out(length, '\0');
                    size_t got = 0;
                    {
                        py::gil_scoped_release release;
                        got = reg.ReadRange(vp, offset, reinterpret_cast<uint8_t *>(out.data()), length);
                    }
                    out.resize(got);
                    return py::bytes(out);
                },
                py::arg("virtual_path"), py::arg("offset"), py::arg("length"))
            .def(
                "read_into",
                [](const vfs::VfsRegistry &reg, const std::string &vp, uint64_t offset, py::handle dst) {
                    auto info = bindings::ContiguousBuffer(dst, true);
                    const size_t cap = static_cast<size_t>(info.size * info.itemsize);
                    py::gil_scoped_release release;
                    return reg.ReadRange(vp, offset, static_cast<uint8_t *>(info.ptr), cap);
                },
                py::arg("virtual_path"), py::arg("offset"), py::arg("destination"))
            .def(
                "read_all",
                [](const vfs::VfsRegistry &reg, const std::string &vp) {
                    std::vector<uint8_t> data;
                    {
                        py::gil_scoped_release release;
                        data = reg.ReadAll(vp);
                    }
                    return py::bytes(reinterpret_cast<const char *>(data.data()), data.size());
                },
                py::arg("virtual_path"))
            .def(
                "materialize",
                [](const vfs::VfsRegistry &reg, const std::string &vp, const std::string &destination) {
                    py::gil_scoped_release release;
                    reg.Materialize(vp, ToFsPath(destination));
                },
                py::arg("virtual_path"), py::arg("destination"))
            .def(
                "try_map_slice",
                [](const vfs::VfsRegistry &reg, const std::string &vp, uint64_t offset, size_t length) -> py::object {
                    auto mapped = reg.TryMapSlice(vp, offset, length);
                    if (!mapped)
                        return py::none();
                    auto holder = std::make_shared<MappedSlicePyView>();
                    holder->slice = std::move(*mapped);
                    return py::cast(std::move(holder));
                },
                py::arg("virtual_path"), py::arg("offset"), py::arg("length"));
    }
    m.def("_vfs_global_registry", &vfs::VfsRegistry::Instance, py::return_value_policy::reference);
}
} // namespace infernux::binding

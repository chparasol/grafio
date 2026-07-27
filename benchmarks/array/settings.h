#ifndef __SETTINGS_H__
#define __SETTINGS_H__

#include <string>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include "settings.h"
#include <iomanip>
#include <string>
#include <sstream>
#include <vector>
#include <map>
#include <memory>
#include <algorithm>
#include <functional>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <getopt.h>
#include <limits>


struct Settings
{
    uint32_t        cudaDevice;
    uint64_t        cudaDeviceId;
    const char*     blockDevicePath;
    const char*     controllerPath;
    uint64_t        controllerId;
    uint32_t        adapter;
    uint32_t        segmentId;
    uint32_t        nvmNamespace;
    bool            doubleBuffered;
    uint64_t        totalOps;
    uint64_t        cacheBytes;
    uint64_t        datasetBytes;
    const char*     accessPattern;
    const char*     distribution;
    // Deprecated compatibility inputs. New runs should use totalOps,
    // cacheBytes, datasetBytes, and accessPattern.
    size_t          numReqs;
    size_t          numPages;
    size_t          startBlock;
    bool            stats;
    const char*     output;
    size_t          numThreads;
    uint32_t        domain;
    uint32_t        bus;
    uint32_t        devfn;
    uint32_t n_ctrls;
    size_t blkSize;
    size_t queueDepth;
    size_t numQueues;
    size_t ringDepth;
    size_t maxOutstanding;
    size_t submitBatch;
    size_t completionBatch;
    size_t bounceBuffers;
    size_t pageSize;
    uint64_t numElems;
    bool random;
    uint64_t ssdtype;
    const char*     remoteTrid;
    uint32_t        remoteNsid;
    uint32_t        remoteWorkerCount;
    int32_t         spdkShmId;
    uint32_t        spdkMemSizeMb;
    bool            spdkHugepageSingleSegments;
    Settings();
    void parseArguments(int argc, char** argv);

    static std::string usageString(const std::string& name);

    std::string getDeviceBDF() const;
};


struct OptionIface;
using std::string;
using std::vector;
using std::make_shared;
typedef std::shared_ptr<OptionIface>  OptionPtr;
typedef std::map<int, OptionPtr> OptionMap;


struct OptionIface
{
    const char*     type;
    const char*     name;
    const char*     description;
    const char*     defaultValue;
    int             hasArgument;

    virtual ~OptionIface() = default;

    OptionIface(const char* type, const char* name, const char* description)
        : type(type), name(name), description(description), defaultValue(nullptr),
          hasArgument(no_argument) { }

    OptionIface(const char* type, const char* name, const char* description, const char* dvalue)
        : type(type), name(name), description(description), defaultValue(dvalue), hasArgument(no_argument) { }

    virtual void parseArgument(const char* optstr, const char* optarg) = 0;

    virtual void throwError(const char*, const char* optarg) const
    {
        throw string("Option ") + name + string(" expects a ") + type + string(", but got `") + optarg + string("'");
    }
};


template <typename T>
struct Option: public OptionIface
{
    T&              value;

    Option() = delete;
    Option(Option&& rhs) = delete;
    Option(const Option& rhs) = delete;

    Option(T& value, const char* type, const char* name, const char* description)
        : OptionIface(type, name, description)
        , value(value)
    {
        hasArgument = required_argument;
    }

    Option(T& value, const char* type, const char* name, const char* description, const char* dvalue)
        : OptionIface(type, name, description, dvalue)
        , value(value)
    {
        hasArgument = required_argument;
    }

    void parseArgument(const char* optstr, const char* optarg) override;
};


template <>
void Option<uint32_t>::parseArgument(const char* optstr, const char* optarg)
{
    char* endptr = nullptr;

    value = std::strtoul(optarg, &endptr, 0);

    if (endptr == nullptr || *endptr != '\0')
    {
        throwError(optstr, optarg);
    }
}

template <>
void Option<int32_t>::parseArgument(const char* optstr, const char* optarg)
{
    char* endptr = nullptr;
    long parsed = std::strtol(optarg, &endptr, 0);

    if (endptr == nullptr || *endptr != '\0' ||
        parsed < std::numeric_limits<int32_t>::min() ||
        parsed > std::numeric_limits<int32_t>::max())
    {
        throwError(optstr, optarg);
    }

    value = static_cast<int32_t>(parsed);
}


template <>
void Option<uint64_t>::parseArgument(const char* optstr, const char* optarg)
{
    char* endptr = nullptr;

    value = std::strtoul(optarg, &endptr, 0);

    if (endptr == nullptr || *endptr != '\0')
    {
        throwError(optstr, optarg);
    }
}


template <>
void Option<bool>::parseArgument(const char* optstr, const char* optarg)
{
    string str(optarg);
    std::transform(str.begin(), str.end(), str.begin(), std::ptr_fun<int, int>(std::tolower));

    if (str == "false" || str == "0" || str == "no" || str == "n" || str == "off" || str == "disable" || str == "disabled")
    {
        value = false;
    }
    else if (str == "true" || str == "1" || str == "yes" || str == "y" || str == "on" || str == "enable" || str == "enabled")
    {
        value = true;
    }
    else
    {
        throwError(optstr, optarg);
    }
}


template <>
void Option<const char*>::parseArgument(const char*, const char* optarg)
{
    value = optarg;
}


struct Range: public Option<uint64_t>
{
    uint64_t      lower;
    uint64_t      upper;

    Range(uint64_t& value, uint64_t lo, uint64_t hi, const char* name, const char* description, const char* dv)
        : Option<uint64_t>(value, "count", name, description, dv)
        , lower(lo)
        , upper(hi)
    { }

    void throwError(const char*, const char*) const override
    {
        if (upper != 0 && lower != 0)
        {
            throw string("Option ") + name + string(" expects a value between ") + std::to_string(lower) + " and " + std::to_string(upper);
        }
        else if (lower != 0)
        {
            throw string("Option ") + name + string(" must be at least ") + std::to_string(lower);
        }
        throw string("Option ") + name + string(" must lower than ") + std::to_string(upper);
    }

    void parseArgument(const char* optstr, const char* optarg) override
    {
        Option<uint64_t>::parseArgument(optstr, optarg);

        if (lower != 0 && value < lower)
        {
            throwError(optstr, optarg);
        }

        if (upper != 0 && value > upper)
        {
            throwError(optstr, optarg);
        }
    }
};



static void setBDF(Settings& settings)
{
    cudaDeviceProp props;

    cudaError_t err = cudaGetDeviceProperties(&props, settings.cudaDevice);
    if (err != cudaSuccess)
    {
        throw string("Failed to get device properties: ") + cudaGetErrorString(err);
    }

    settings.domain = props.pciDomainID;
    settings.bus = props.pciBusID;
    settings.devfn = props.pciDeviceID;
}


string Settings::getDeviceBDF() const
{
    using namespace std;
    ostringstream s;

    s << setfill('0') << setw(4) << hex << domain
        << ":" << setfill('0') << setw(2) << hex << bus
        << ":" << setfill('0') << setw(2) << hex << devfn
        << ".0";

    return s.str();
}



string Settings::usageString(const string& name)
{
    //return "Usage: " + name + " --ctrl=identifier [options]\n"
        //+  "   or: " + name + " --block-device=path [options]";
    return "\n";
}



static string helpString(const string& /*name*/, OptionMap& options)
{
    using namespace std;
    ostringstream s;

    s << "" << left
        << setw(22) << "OPTION"
        << setw(2) << " "
        << setw(16) << "TYPE"
        << setw(14) << "DEFAULT"
        << setw(36) << "DESCRIPTION"
        << endl;

    for (const auto& optPair: options)
    {
        const auto& opt = optPair.second;
        s << "  " << left
            << setw(20) << opt->name
            << setw(16) << opt->type
            << setw(14) << (opt->defaultValue != nullptr ? opt->defaultValue : "")
            << setw(36) << opt->description
            << endl;
    }

    return s.str();
}


static void createLongOptions(vector<option>& options, string& optionString, const OptionMap& parsers)
{
    options.push_back(option{ .name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h' });
    optionString = ":h";

    for (const auto& parserPair: parsers)
    {
        int shortOpt = parserPair.first;
        const OptionPtr& parser = parserPair.second;

        option opt;
        opt.name = parser->name;
        opt.has_arg = parser->hasArgument;
        opt.flag = nullptr;
        opt.val = shortOpt;

        options.push_back(opt);

        if ('0' <= shortOpt && shortOpt <= 'z')
        {
            optionString += (char) shortOpt;
            if (parser->hasArgument == required_argument)
            {
                optionString += ":";
            }
        }
    }

    options.push_back(option{ .name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0 });
}


static void verifyCudaDevice(int device)
{
    int deviceCount = 0;

    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess)
    {
        throw string("Unexpected error: ") + cudaGetErrorString(err);
    }

    if (device < 0 || device >= deviceCount)
    {
        throw string("Invalid CUDA device: ") + std::to_string(device);
    }
}


static void verifyNumberOfThreads(size_t numThreads)
{
    size_t i = 0;

    while ((1ULL << i) <= 32)
    {
        if ((1ULL << i) == numThreads)
        {
            return;
        }

        ++i;
    }

    throw string("Invalid number of threads, must be a power of 2");
}



void Settings::parseArguments(int argc, char** argv)
{
    OptionMap parsers = {
#ifdef __DIS_CLUSTER__
        {'c', OptionPtr(new Option<uint64_t>(controllerId, "fdid", "ctrl", "NVM controller device identifier"))},
        {'f', OptionPtr(new Option<uint64_t>(cudaDeviceId, "fdid", "fdid", "CUDA device FDID"))},
        {'a', OptionPtr(new Option<uint32_t>(adapter, "number", "adapter", "DIS adapter number", "0"))},
        {'S', OptionPtr(new Option<uint32_t>(segmentId, "offset", "segment", "DIS segment identifier offset", "0"))},
#else
        //{'c', OptionPtr(new Option<const char*>(controllerPath, "path", "ctrl", "NVM controller device path"))},
#endif
        {'g', OptionPtr(new Option<uint32_t>(cudaDevice, "number", "gpu", "specify CUDA device", "0"))},
        {'k', OptionPtr(new Option<uint32_t>(n_ctrls, "number", "n_ctrls", "specify number of NVMe controllers", "1"))},
        //{'i', OptionPtr(new Option<uint32_t>(nvmNamespace, "identifier", "namespace", "NVM namespace identifier", "1"))},
        //{'B', OptionPtr(new Option<bool>(doubleBuffered, "bool", "double-buffer", "double buffer disk reads", "false"))},
        //{'r', OptionPtr(new Option<bool>(stats, "bool", "stats", "print statistics", "false"))},
        {'D', OptionPtr(new Range(datasetBytes, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "dataset_bytes", "backing array size in bytes", "17179869184"))},
        {'C', OptionPtr(new Range(cacheBytes, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "cache_bytes", "GPU page cache size in bytes", "4194304"))},
        {'O', OptionPtr(new Range(totalOps, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "total_ops", "total number of uint64 element accesses", "64"))},
        {'A', OptionPtr(new Option<const char*>(accessPattern, "name", "access_pattern", "access pattern: sequential or random", "random"))},
        {'X', OptionPtr(new Option<const char*>(distribution, "name", "distribution", "random distribution (currently only uniform)", "uniform"))},
        {'n', OptionPtr(new Range(numReqs, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "reqs", "deprecated: requests per thread; use total_ops", ""))},
        {'p', OptionPtr(new Range(numPages, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "pages", "deprecated: cache page count; use cache_bytes", ""))},
        {'P', OptionPtr(new Range(pageSize, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "page_size", "size of page in cache", "4096"))},
        {'t', OptionPtr(new Range(numThreads, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "threads", "number of CUDA threads", "64"))},
        {'b', OptionPtr(new Range(blkSize, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "blk_size", "CUDA thread block size", "64"))},
        {'d', OptionPtr(new Range(queueDepth, 2, 65536, "queue_depth", "queue depth per queue", "16"))},
        {'q', OptionPtr(new Range(numQueues, 1, 65536, "num_queues", "number of queues per controller", "1"))},
        {'l', OptionPtr(new Range(ringDepth, 2, UINT32_MAX, "ring_depth", "request/completion ring depth", "128"))},
        {'m', OptionPtr(new Range(maxOutstanding, 1, UINT32_MAX, "max_outstanding", "maximum outstanding requests per worker", "16"))},
        {'j', OptionPtr(new Range(submitBatch, 1, UINT32_MAX, "submit_batch", "maximum submissions processed per worker poll", "16"))},
        {'v', OptionPtr(new Range(completionBatch, 1, UINT32_MAX, "completion_batch", "maximum completions processed per worker poll", "16"))},
        {'B', OptionPtr(new Range(bounceBuffers, 1, UINT32_MAX, "bounce_buffers", "bounce buffers available per worker", "16"))},
        {'e', OptionPtr(new Range(numElems, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "num_elems", "deprecated: uint64 element count; use dataset_bytes", ""))},
        {'r', OptionPtr(new Option<bool>(random, "bool", "random", "deprecated: true=random, false=sequential; use access_pattern", ""))},
        {'R', OptionPtr(new Option<const char*>(remoteTrid, "trid", "remote_trid", "NVMe-oF transport id string"))},
        {'N', OptionPtr(new Option<uint32_t>(remoteNsid, "identifier", "remote_nsid", "remote namespace id", "0"))},
        {'W', OptionPtr(new Option<uint32_t>(remoteWorkerCount, "count", "remote_workers", "number of remote SPDK workers/qpairs", "1"))},
        {'I', OptionPtr(new Option<int32_t>(spdkShmId, "identifier", "spdk_shm_id", "SPDK shared memory id", "-1"))},
        {'M', OptionPtr(new Option<uint32_t>(spdkMemSizeMb, "count", "spdk_mem_mb", "SPDK memory size in MB", "0"))},
        {'U', OptionPtr(new Option<bool>(spdkHugepageSingleSegments, "bool", "spdk_single_seg", "SPDK hugepage single segments", "false"))},
        //{'o', OptionPtr(new Option<const char*>(output, "path", "output", "output read data to file"))},
        //{'s', OptionPtr(new Option<uint64_t>(startBlock, "offset", "offset", "number of blocks to offset", "0"))},
        //{'j', OptionPtr(new Option<const char*>(blockDevicePath, "path", "block-device", "path to block device"))}
        {'S', OptionPtr(new Range(ssdtype, 0, 2, "ssd", "type of SSD to use 0->Samsung, 1->Intel", "0"))},
    };

    string optionString;
    vector<option> options;
    createLongOptions(options, optionString, parsers);

    int index;
    int option;
    OptionMap::iterator parser;

    while ((option = getopt_long(argc, argv, optionString.c_str(), &options[0], &index)) != -1)
    {
        switch (option)
        {
            case '?':
                throw string("Unknown option: `") + argv[optind - 1] + string("'");

            case ':':
                throw string("Missing argument for option `") + argv[optind - 1] + string("'");

            case 'h':
                throw helpString(argv[0], parsers);

            default:
                parser = parsers.find(option);
                if (parser == parsers.end())
                {
                    throw string("Unknown option: `") + argv[optind - 1] + string("'");
                }
                parser->second->parseArgument(argv[optind - 1], optarg);
                break;
        }
    }
/*
#ifdef __DIS_CLUSTER__
    if (blockDevicePath == nullptr && controllerId == 0)
    {
        throw string("No block device or NVM controller specified");
    }
    else if (blockDevicePath != nullptr && controllerId != 0)
    {
        throw string("Either block device or NVM controller must be specified, not both!");
    }
#else
    if (blockDevicePath == nullptr && controllerPath == nullptr)
    {
        throw string("No block device or NVM controller specified");
    }
    else if (blockDevicePath != nullptr && controllerPath != nullptr)
    {
        throw string("Either block device or NVM controller must be specified, not both!");
    }
#endif

    if (blockDevicePath != nullptr && doubleBuffered)
    {
        throw string("Double buffered reading from block device is not supported");
    }
*/
    constexpr uint64_t default_dataset_bytes = 17179869184ULL;
    constexpr uint64_t default_cache_bytes = 4194304ULL;
    constexpr uint64_t default_total_ops = 64ULL;

    if (datasetBytes != 0 && numElems != 0) {
        throw string("dataset_bytes and deprecated num_elems cannot be used together");
    }
    if (datasetBytes == 0) {
        if (numElems != 0) {
            if (numElems > std::numeric_limits<uint64_t>::max() / sizeof(uint64_t)) {
                throw string("num_elems is too large");
            }
            datasetBytes = numElems * sizeof(uint64_t);
        } else {
            datasetBytes = default_dataset_bytes;
        }
    }

    if (cacheBytes != 0 && numPages != 0) {
        throw string("cache_bytes and deprecated pages cannot be used together");
    }
    if (cacheBytes == 0) {
        if (numPages != 0) {
            if (numPages > std::numeric_limits<uint64_t>::max() / pageSize) {
                throw string("pages * page_size is too large");
            }
            cacheBytes = numPages * pageSize;
        } else {
            cacheBytes = default_cache_bytes;
        }
    }

    if (totalOps != 0 && numReqs != 0) {
        throw string("total_ops and deprecated reqs cannot be used together");
    }
    if (totalOps == 0) {
        if (numReqs != 0) {
            if (numThreads > std::numeric_limits<uint64_t>::max() / numReqs) {
                throw string("threads * reqs is too large");
            }
            totalOps = numThreads * numReqs;
        } else {
            totalOps = default_total_ops;
        }
    }

    if (accessPattern != nullptr) {
        string pattern(accessPattern);
        std::transform(pattern.begin(), pattern.end(), pattern.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (pattern == "random") {
            random = true;
        } else if (pattern == "sequential") {
            random = false;
        } else {
            throw string("access_pattern must be sequential or random");
        }
    }

    if (distribution == nullptr) {
        distribution = "uniform";
    } else {
        string distribution_name(distribution);
        std::transform(distribution_name.begin(), distribution_name.end(), distribution_name.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (distribution_name != "uniform") {
            throw string("distribution currently supports only uniform");
        }
        distribution = "uniform";
    }

    if (datasetBytes % sizeof(uint64_t) != 0) {
        throw string("dataset_bytes must be a multiple of the uint64 element size");
    }
    if (datasetBytes % pageSize != 0) {
        throw string("dataset_bytes must be an exact multiple of page_size");
    }
    if (cacheBytes % pageSize != 0) {
        throw string("cache_bytes must be an exact multiple of page_size");
    }
    if (ringDepth <= maxOutstanding) {
        throw string("ring_depth must exceed max_outstanding");
    }
    if (blkSize > 1024) {
        throw string("blk_size must not exceed 1024 CUDA threads");
    }

    verifyCudaDevice(cudaDevice);
    //verifyNumberOfThreads(numThreads);
    setBDF(*this);
}


Settings::Settings()
{
    cudaDevice = 0;
    cudaDeviceId = 0;
    blockDevicePath = nullptr;
    controllerPath = nullptr;
    controllerId = 0;
    adapter = 0;
    segmentId = 0;
    nvmNamespace = 1;
    doubleBuffered = false;
    totalOps = 0;
    cacheBytes = 0;
    datasetBytes = 0;
    accessPattern = nullptr;
    distribution = nullptr;
    numReqs = 0;
    numPages = 0;
    startBlock = 0;
    stats = false;
    output = nullptr;
    numThreads = 64;
    blkSize = 64;
    domain = 0;
    bus = 0;
    devfn = 0;
    n_ctrls = 1;
    queueDepth = 16;
    numQueues = 1;
    ringDepth = 128;
    maxOutstanding = 16;
    submitBatch = 16;
    completionBatch = 16;
    bounceBuffers = 16;
    pageSize = 4096;
    numElems = 0;
    random = true;
    ssdtype = 0;
    remoteTrid = nullptr;
    remoteNsid = 0;
    remoteWorkerCount = 1;
    spdkShmId = -1;
    spdkMemSizeMb = 0;
    spdkHugepageSingleSegments = false;
}




#endif

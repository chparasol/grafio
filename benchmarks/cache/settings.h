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

#define WARP 0
#define BLK 1


#define ORIG 0
#define COAL 1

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
    uint64_t        scanBytes;
    uint64_t        warmupBytes;
    uint64_t        warmupSeed;
    uint64_t        measurementSeed;
    uint64_t        cacheBytes;
    uint64_t        datasetBytes;
    size_t          startBlock;
    bool            stats;
    const char*     output;
    size_t          numThreads;
    uint32_t        domain;
    uint32_t        bus;
    uint32_t        devfn;
    uint32_t        gran;
    uint32_t       type;
    uint32_t n_ctrls;
    size_t blkSize;
    size_t queueDepth;
    size_t numQueues;
    size_t pageSize;
    uint32_t random;
    uint32_t accessType;
    uint64_t stride;
    const char*     remoteTrid;
    uint32_t        remoteNsid;
    uint32_t        remoteWorkerCount;
    uint32_t        remoteQueueDepth;
    uint32_t        remoteQueueRequests;
    uint32_t        remoteMaxOutstanding;
    uint32_t        remoteRingDepth;
    uint32_t        remoteSubmitBatch;
    uint32_t        remoteCompletionBatch;
    uint32_t        asyncPageCacheWindow;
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
        : type(type), name(name), description(description), defaultValue(nullptr), hasArgument(no_argument) { }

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
        << setw(32) << "OPTION"
        << setw(2) << " "
        << setw(16) << "TYPE"
        << setw(10) << "DEFAULT"
        << setw(36) << "DESCRIPTION"
        << endl;

    for (const auto& optPair: options)
    {
        const auto& opt = optPair.second;
        s << "  " << left
            << setw(32) << opt->name
            << setw(16) << opt->type
            << setw(10) << (opt->defaultValue != nullptr ? opt->defaultValue : "")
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
    enum : int {
        OPT_SCAN_BYTES = 1000,
        OPT_WARMUP_BYTES,
        OPT_WARMUP_SEED,
        OPT_MEASUREMENT_SEED,
        OPT_CACHE_BYTES,
        OPT_DATASET_BYTES,
        OPT_REMOTE_MAX_OUTSTANDING,
        OPT_REMOTE_RING_DEPTH,
        OPT_REMOTE_SUBMIT_BATCH,
        OPT_REMOTE_COMPLETION_BATCH,
        OPT_ASYNC_PAGE_CACHE_WINDOW,
    };
    OptionMap parsers = {
#ifdef __DIS_CLUSTER__
        {'c', OptionPtr(new Option<uint64_t>(controllerId, "fdid", "ctrl", "NVM controller device identifier"))},
        {'f', OptionPtr(new Option<uint64_t>(cudaDeviceId, "fdid", "fdid", "CUDA device FDID"))},
        {'a', OptionPtr(new Option<uint32_t>(adapter, "number", "adapter", "DIS adapter number", "0"))},
        //{'S', OptionPtr(new Option<uint32_t>(segmentId, "offset", "segment", "DIS segment identifier offset", "0"))},
#else
        //{'c', OptionPtr(new Option<const char*>(controllerPath, "path", "ctrl", "NVM controller device path"))},
#endif
        {'g', OptionPtr(new Option<uint32_t>(cudaDevice, "number", "gpu", "specify CUDA device", "0"))},
        {'k', OptionPtr(new Option<uint32_t>(n_ctrls, "number", "n_ctrls", "specify number of NVMe controllers", "1"))},
        //{'i', OptionPtr(new Option<uint32_t>(nvmNamespace, "identifier", "namespace", "NVM namespace identifier", "1"))},
        //{'B', OptionPtr(new Option<bool>(doubleBuffered, "bool", "double-buffer", "double buffer disk reads", "false"))},
        //{'r', OptionPtr(new Option<bool>(stats, "bool", "stats", "print statistics", "false"))},
        {OPT_SCAN_BYTES, OptionPtr(new Range(scanBytes, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "scan_bytes", "logical bytes processed during the measured phase", "8192"))},
        {OPT_WARMUP_BYTES, OptionPtr(new Range(warmupBytes, 0, (uint64_t)std::numeric_limits<uint64_t>::max, "warmup_bytes", "logical bytes processed before measurement; 0 disables warm-up", "0"))},
        {OPT_WARMUP_SEED, OptionPtr(new Option<uint64_t>(warmupSeed, "uint64_t", "warmup_seed", "random-trace seed for the warm-up phase", "0"))},
        {OPT_MEASUREMENT_SEED, OptionPtr(new Option<uint64_t>(measurementSeed, "uint64_t", "measurement_seed", "random-trace seed for the measured phase", "1"))},
        {OPT_CACHE_BYTES, OptionPtr(new Range(cacheBytes, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "cache_bytes", "page-cache capacity in bytes", "4194304"))},
        {OPT_DATASET_BYTES, OptionPtr(new Range(datasetBytes, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "dataset_bytes", "backing dataset size in bytes", "17179869184"))},
        {'P', OptionPtr(new Range(pageSize, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "page_size", "size of page in cache", "4096"))},
        {'t', OptionPtr(new Range(numThreads, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "threads", "number of CUDA threads", "64"))},
        {'b', OptionPtr(new Range(blkSize, 1, (uint64_t)std::numeric_limits<uint64_t>::max, "blk_size", "CUDA thread block size", "64"))},
        {'d', OptionPtr(new Range(queueDepth, 2, 65536, "queue_depth", "queue depth per queue", "16"))},
        {'q', OptionPtr(new Range(numQueues, 1, 65536, "num_queues", "number of queues per controller", "1"))},
        {'r', OptionPtr(new Option<uint32_t>(random, "uint32_t", "random", "if true the random access benchmark runs, if false the sequential access benchmark runs", "1"))},
        {'o', OptionPtr(new Option<uint32_t>(accessType, "choice", "access_type", "access type: 0=read, 1=write", "0"))},
        {'S', OptionPtr(new Option<uint64_t>(stride, "number", "STRIDE", "Hashing stride factor for cc. It is calculated as P = stride. Assumes power of 2", "1"))},
        {'R', OptionPtr(new Option<const char*>(remoteTrid, "trid", "remote_trid", "NVMe-oF transport id string"))},
        {'N', OptionPtr(new Option<uint32_t>(remoteNsid, "identifier", "remote_nsid", "remote namespace id", "0"))},
        {'W', OptionPtr(new Option<uint32_t>(remoteWorkerCount, "count", "remote_workers", "number of remote SPDK workers/qpairs", "4"))},
        {'D', OptionPtr(new Option<uint32_t>(remoteQueueDepth, "count", "remote_queue_depth", "SPDK NVMe-oF I/O QPair queue depth", "256"))},
        {'X', OptionPtr(new Option<uint32_t>(remoteQueueRequests, "count", "remote_queue_requests", "SPDK request objects allocated per remote QPair", "512"))},
        {OPT_REMOTE_MAX_OUTSTANDING, OptionPtr(new Option<uint32_t>(remoteMaxOutstanding, "count", "remote_max_outstanding", "maximum outstanding bridge requests per remote worker", "32"))},
        {OPT_REMOTE_RING_DEPTH, OptionPtr(new Option<uint32_t>(remoteRingDepth, "count", "remote_ring_depth", "GPU/CPU request and completion ring depth", "1024"))},
        {OPT_REMOTE_SUBMIT_BATCH, OptionPtr(new Option<uint32_t>(remoteSubmitBatch, "count", "remote_submit_batch", "maximum requests submitted per remote worker service pass", "32"))},
        {OPT_REMOTE_COMPLETION_BATCH, OptionPtr(new Option<uint32_t>(remoteCompletionBatch, "count", "remote_completion_batch", "maximum completions polled per remote worker service pass", "32"))},
        {OPT_ASYNC_PAGE_CACHE_WINDOW, OptionPtr(new Option<uint32_t>(asyncPageCacheWindow, "count", "async_page_cache_window", "per-warp suspended page-access task window; supports read and write; 0 selects the blocking cache path", "0"))},
        {'I', OptionPtr(new Option<int32_t>(spdkShmId, "identifier", "spdk_shm_id", "SPDK shared memory id", "-1"))},
        {'M', OptionPtr(new Option<uint32_t>(spdkMemSizeMb, "count", "spdk_mem_mb", "SPDK memory size in MB", "0"))},
        {'U', OptionPtr(new Option<bool>(spdkHugepageSingleSegments, "bool", "spdk_single_seg", "SPDK hugepage single segments", "false"))},

        {'G', OptionPtr(new Option<uint32_t>(gran, "choice", "gran", "specify granularity: 0->WARP; 1->BLK", "0"))},
        {'T', OptionPtr(new Option<uint32_t>(type, "choice", "type", "specify type: 0->ORIG; 1->COAL", "0"))},
        //{'o', OptionPtr(new Option<const char*>(output, "path", "output", "output read data to file"))},
        //{'s', OptionPtr(new Option<uint64_t>(startBlock, "offset", "offset", "number of blocks to offset", "0"))},
        //{'j', OptionPtr(new Option<const char*>(blockDevicePath, "path", "block-device", "path to block device"))}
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
    scanBytes = 8192;
    warmupBytes = 0;
    warmupSeed = 0;
    measurementSeed = 1;
    cacheBytes = 4194304;
    datasetBytes = 17179869184ULL;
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
    pageSize = 4096;
    random = 1;
    accessType = 0;
    stride = 1;
    remoteTrid = nullptr;
    remoteNsid = 0;
    remoteWorkerCount = 4;
    remoteQueueDepth = 256;
    remoteQueueRequests = 512;
    remoteMaxOutstanding = 32;
    remoteRingDepth = 1024;
    remoteSubmitBatch = 32;
    remoteCompletionBatch = 32;
    asyncPageCacheWindow = 0;
    spdkShmId = -1;
    spdkMemSizeMb = 0;
    spdkHugepageSingleSegments = false;
    gran = WARP;
    type = ORIG;
}




#endif

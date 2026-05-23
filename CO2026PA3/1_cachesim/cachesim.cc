// See LICENSE for license details.

#include "cachesim.h"
#include "common.h"
#include <cstdlib>
#include <iostream>
#include <iomanip>

#include <map>
#include <cstdint>

// ----- [上機考好記神招] -----
// 用 Tag 指標的記憶體位址當作 Key，記錄它最後被使用的時間
static std::map<uint64_t*, uint64_t> lru_table; 
// 針對 Fully Associative Cache 使用的 LRU table
static std::map<uint64_t, uint64_t> fa_lru_table; 
static uint64_t global_time = 0; // 全域計時器
// ----------------------------

cache_sim_t::cache_sim_t(size_t _sets, size_t _ways, size_t _linesz, const char* _name)
: sets(_sets), ways(_ways), linesz(_linesz), name(_name), log(false)
{
  init();
}

static void help()
{
  std::cerr << "Cache configurations must be of the form" << std::endl;
  std::cerr << "  sets:ways:blocksize" << std::endl;
  std::cerr << "where sets, ways, and blocksize are positive integers, with" << std::endl;
  std::cerr << "sets, ways and blocksize powers of two and blocksize at least 8." << std::endl;
  exit(1);
}

cache_sim_t* cache_sim_t::construct(const char* config, const char* name)
{
  const char* wp = strchr(config, ':');
  if (!wp++) help();
  const char* bp = strchr(wp, ':');
  if (!bp++) help();

  size_t sets = atoi(std::string(config, wp).c_str());
  size_t ways = atoi(std::string(wp, bp).c_str());
  size_t linesz = atoi(bp);

  if (ways > 4 /* empirical */ && sets == 1)
    return new fa_cache_sim_t(ways, linesz, name);
  return new cache_sim_t(sets, ways, linesz, name);
}

void cache_sim_t::init()
{
  if (sets == 0 || (sets & (sets-1)))
    help();
  if (ways == 0 || (ways & (ways-1)))
    help();
  if (linesz < 8 || (linesz & (linesz-1)))
    help();

  idx_shift = 0;
  for (size_t x = linesz; x>1; x >>= 1)
    idx_shift++;

  tags = new uint64_t[sets*ways]();

  read_accesses = 0;
  read_misses = 0;
  bytes_read = 0;
  write_accesses = 0;
  write_misses = 0;
  bytes_written = 0;
  writebacks = 0;
  evictions = 0;

  miss_handler = NULL;
}

cache_sim_t::cache_sim_t(const cache_sim_t& rhs)
 : sets(rhs.sets), ways(rhs.ways), linesz(rhs.linesz),
   idx_shift(rhs.idx_shift), name(rhs.name), log(false)
{
  tags = new uint64_t[sets*ways];
  memcpy(tags, rhs.tags, sets*ways*sizeof(uint64_t));
}

cache_sim_t::~cache_sim_t()
{
  print_stats();
  delete [] tags;
}

void cache_sim_t::print_stats()
{
  float mr = 100.0f*(read_misses+write_misses)/(read_accesses+write_accesses);

  std::cout << std::setprecision(3) << std::fixed;
  std::cout << name << " ";
  std::cout << "Bytes Read:            " << bytes_read << std::endl;
  std::cout << name << " ";
  std::cout << "Bytes Written:         " << bytes_written << std::endl;
  std::cout << name << " ";
  std::cout << "Read Accesses:         " << read_accesses << std::endl;
  std::cout << name << " ";
  std::cout << "Write Accesses:        " << write_accesses << std::endl;
  std::cout << name << " ";
  std::cout << "Read Misses:           " << read_misses << std::endl;
  std::cout << name << " ";
  std::cout << "Write Misses:          " << write_misses << std::endl;
  std::cout << name << " ";
  std::cout << "Writebacks:            " << writebacks << std::endl;
  std::cout << name << " ";
  std::cout << "Miss Rate:             " << mr << '%' << std::endl;
}

uint64_t* cache_sim_t::check_tag(uint64_t addr)
{
  size_t idx = (addr >> idx_shift) & (sets-1);
  size_t tag = (addr >> idx_shift) | VALID;

  for (size_t i = 0; i < ways; i++) {
    if (tag == (tags[idx*ways + i] & ~DIRTY)) {
      // 【修改點】：Hit 的時候，更新該 Block 的時間戳記
      lru_table[&tags[idx*ways + i]] = ++global_time; 
      return &tags[idx*ways + i];
    }
  }
  return NULL;
}

uint64_t cache_sim_t::victimize(uint64_t addr)
{
  size_t idx = (addr >> idx_shift) & (sets-1);
  
  // 【修改點】：拔掉原本的 lfsr，改用 LRU 尋找 Victim
  size_t lru_way = 0;
  uint64_t min_time = UINT64_MAX; // 設為最大值

  for (size_t i = 0; i < ways; i++) {
    uint64_t* curr_block = &tags[idx*ways + i];
    
    // 條件 1：如果有 Valid == 0 (空位)，直接無條件使用，不需替換
    if ((*curr_block & VALID) == 0) {
      lru_way = i;
      break; 
    }
    // 條件 2：找 lru_table 裡時間最小 (最舊) 的
    if (lru_table[curr_block] < min_time) {
      min_time = lru_table[curr_block];
      lru_way = i;
    }
  }

  uint64_t victim = tags[idx*ways + lru_way];
  tags[idx*ways + lru_way] = (addr >> idx_shift) | VALID;
  
  // 【修改點】：新的資料放進來，更新時間戳記
  lru_table[&tags[idx*ways + lru_way]] = ++global_time;
  return victim;
}

void cache_sim_t::access(uint64_t addr, size_t bytes, bool store)
{
  store ? write_accesses++ : read_accesses++;
  (store ? bytes_written : bytes_read) += bytes;

  uint64_t* hit_way = check_tag(addr);
  if (likely(hit_way != NULL))
  {
    if (store)
      *hit_way |= DIRTY;
    return;
  }

  store ? write_misses++ : read_misses++;
  if (log)
  {
    std::cerr << name << " "
              << (store ? "write" : "read") << " miss 0x"
              << std::hex << addr << std::endl;
  }

  uint64_t victim = victimize(addr);

  if ((victim & (VALID | DIRTY)) == (VALID | DIRTY))
  {
    uint64_t dirty_addr = (victim & ~(VALID | DIRTY)) << idx_shift;
    if (miss_handler)
      miss_handler->access(dirty_addr, linesz, true);
    writebacks++;
  }

  if (miss_handler)
    miss_handler->access(addr & ~(linesz-1), linesz, false);

  if (store)
    *check_tag(addr) |= DIRTY;
}

void cache_sim_t::clean_invalidate(uint64_t addr, size_t bytes, bool clean, bool inval)
{
  uint64_t start_addr = addr & ~(linesz-1);
  uint64_t end_addr = (addr + bytes + linesz-1) & ~(linesz-1);
  uint64_t cur_addr = start_addr;
  while (cur_addr < end_addr) {
    uint64_t* hit_way = check_tag(cur_addr);
    if (likely(hit_way != NULL))
    {
      if (clean) {
        if (*hit_way & DIRTY) {
          writebacks++;
          *hit_way &= ~DIRTY;
        }
      }

      if (inval)
        *hit_way &= ~VALID;
    }
    cur_addr += linesz;
  }
  if (miss_handler)
    miss_handler->clean_invalidate(addr, bytes, clean, inval);
}

fa_cache_sim_t::fa_cache_sim_t(size_t ways, size_t linesz, const char* name)
  : cache_sim_t(1, ways, linesz, name)
{
}

uint64_t* fa_cache_sim_t::check_tag(uint64_t addr)
{
  auto it = tags.find(addr >> idx_shift);
  if (it != tags.end()) {
    // 【修改點】：Hit 時更新時間
    fa_lru_table[addr >> idx_shift] = ++global_time;
    return &it->second;
  }
  return NULL;
}

uint64_t fa_cache_sim_t::victimize(uint64_t addr)
{
  uint64_t old_tag = 0;
  if (tags.size() == ways)
  {
    // 【修改點】：空間滿了，尋找最舊的 Tag 刪除
    auto lru_it = tags.begin();
    uint64_t min_time = UINT64_MAX;
    
    for (auto it = tags.begin(); it != tags.end(); ++it) {
        if (fa_lru_table[it->first] < min_time) {
            min_time = fa_lru_table[it->first];
            lru_it = it;
        }
    }
    old_tag = lru_it->second;
    tags.erase(lru_it);
    fa_lru_table.erase(lru_it->first); // 記得清掉舊時間
  }
  
  uint64_t tag_key = addr >> idx_shift;
  tags[tag_key] = tag_key | VALID;
  // 【修改點】：寫入新時間
  fa_lru_table[tag_key] = ++global_time;
  
  return old_tag;
}

// OVERLOAD for our PA3. DO NOT MODIFY
void cache_sim_t::access(uint64_t addr, size_t bytes, bool store, bool verbose) 
{
  store ? write_accesses++ : read_accesses++;
  (store ? bytes_written : bytes_read) += bytes;

  uint64_t* hit_way = check_tag(addr);
  if (likely(hit_way != NULL))
  {
    if(verbose) {
      std::cout << (store?"S ":"L ") << std::hex << addr << ',' << std::dec << bytes << " hit " << std::endl;
    }

    if (store)
      *hit_way |= DIRTY;
  
    return;
  }

  store ? write_misses++ : read_misses++;
  if (log)
  {
    std::cerr << name << " "
              << (store ? "write" : "read") << " miss 0x"
              << std::hex << addr << std::endl;
  }

  uint64_t victim = victimize(addr);

  if (victim & VALID) {
    evictions++;
  }

  if(verbose) {
    std::cout << (store?"S ":"L ") << std::hex << addr << ',' << std::dec <<bytes << " miss " << ((victim&VALID)?"eviction ":"") << std::endl;
  }

  if ((victim & (VALID | DIRTY)) == (VALID | DIRTY))
  {
    uint64_t dirty_addr = (victim & ~(VALID | DIRTY)) << idx_shift;
    if (miss_handler)
      miss_handler->access(dirty_addr, linesz, true);
    writebacks++;
  }

  if (miss_handler)
    miss_handler->access(addr & ~(linesz-1), linesz, false);

  if (store)
    *check_tag(addr) |= DIRTY;
}
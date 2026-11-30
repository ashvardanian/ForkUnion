/**
 *  @file .github/cloud-init/numa-domains.c
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Prints the harvest's memory-domain count through the C ABI, for the NUMA guest's log.
 */
#include <stdio.h> // `printf`

#include "forkunion/forkunion.h" // `fu_topology_new`, `fu_memory_domains_count`, `fu_topology_delete`

int main(void) {
    fu_topology_t topology = NULL;
    size_t domains = 0;
    if (fu_topology_new(&topology) != fu_success_k) return 1;
    if (fu_memory_domains_count(topology, &domains) != fu_success_k) return 1;
    printf("FORKUNION_VM_HARVESTED=%zu nodes\n", domains);
    fu_topology_delete(topology);
    return 0;
}

// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

// This header does not have guards because it is included multiple times.

// List each backend registration function once here.
// This will be expanded inside @ref CeedRegisterAll() to call each registration function in the order listed, and also to define weak symbol aliases
// for backends that are not configured.

CEED_BACKEND(CeedRegister_Metal, 1, "/gpu/metal")
